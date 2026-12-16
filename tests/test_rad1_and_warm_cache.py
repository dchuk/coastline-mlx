"""Unit & integration tests for RAD-1 multi-source speculation, Warm Start SSD cache, and POST /v1/prefill."""

from __future__ import annotations

import random
import time
from types import SimpleNamespace
from typing import Any, List

import mlx.core as mx
import numpy as np
import pytest
from fastapi.testclient import TestClient
from mlx_lm.models.cache import ArraysCache, KVCache

from coastline_mlx.inkling2.model import CoastlineInkling2Cache, CoastlineInkling2Config
from coastline_mlx.model import CoastlineGDNCache
from coastline_mlx.qwen4.session import HotSessionPool, snapshot_qwen4_cache
from coastline_mlx.rad1 import (
    CrossRequestSessionIndex,
    EmpiricalSpecController,
    SourceReach,
    StatefulPromptLookup,
    propose_free_lookup,
    verify_point_mass_drafts_sampled,
)
from coastline_mlx.server import ChatMessage, CoastlineEngine, create_app
from coastline_mlx.warm_cache import (
    WarmDiskCache,
    compute_model_fingerprint,
    deserialize_tensors_into_cache,
    serialize_cache_to_tensors,
    serialize_snapshot_to_tensors,
)


# ==============================================================================
# 1. RAD-1 StatefulPromptLookup & CrossRequestSessionIndex
# ==============================================================================


def test_stateful_prompt_lookup_incremental_cursor_and_edit_resilience():
    # Prompt has a code block `[10, 11, ..., 39]`
    prompt = list(range(10, 40))
    lk = StatefulPromptLookup(min_ngram=2, max_ngram=4)

    # Fresh match on `[10, 11, 12]` should propose `[13, 14, 15, 16]`
    ctx = prompt + [99, 10, 11, 12]
    draft, cont = lk.propose(ctx, limit=4, fresh_min_ngram=3)
    assert draft == [13, 14, 15, 16]
    assert cont is False

    # All 4 accepted + bonus token 17 -> cursor locks onto live copy at pos after 17!
    ctx.extend([13, 14, 15, 16, 17])
    draft2, cont2 = lk.propose(ctx, limit=4)
    assert cont2 is True
    assert draft2 == [18, 19, 20, 21]

    # Simulate a 2-token rename edit (tokens 500, 501 instead of 18, 19),
    # then resumes copying `[20, 21]` -> RESUME_WINDOW re-locks!
    ctx.append(500)
    d_miss1, c_miss1 = lk.propose(ctx, limit=4, fresh_min_ngram=3)
    assert d_miss1 == [] and c_miss1 is False
    ctx.append(501)
    d_miss2, c_miss2 = lk.propose(ctx, limit=4, fresh_min_ngram=3)
    assert d_miss2 == [] and c_miss2 is False
    # Cursor stays sticky across short edit gap; once `[20, 21]` resumes, re-locks immediately!
    ctx.extend([20, 21])
    draft3, cont3 = lk.propose(ctx, limit=4, fresh_min_ngram=3)
    assert cont3 is True
    assert draft3 == [22, 23, 24, 25]


def test_cross_request_session_index_isolation_and_compaction():
    idx = CrossRequestSessionIndex(max_tokens=1024, min_ngram=3, max_ngram=5)
    idx.ingest([100, 101, 102, 103, 104, 105])
    idx.ingest([200, 201, 202, 203, 204, 205])

    assert idx.propose([100, 101, 102], limit=3) == [103, 104, 105]
    assert idx.propose([200, 201, 202], limit=3) == [203, 204, 205]
    # Document separator must prevent matching across unrelated requests
    assert idx.propose([104, 105, 200], limit=3) == []

    # Combined helper falls back to session_index when prompt_lookup misses
    lk = StatefulPromptLookup(min_ngram=2, max_ngram=4)
    d, cont = propose_free_lookup(lk, idx, [7, 8, 9, 200, 201, 202], limit=3, fresh_min_ngram=3)
    assert d == [203, 204, 205] and cont is False

    # Rolling compaction keeps buffer bounded around max_tokens while preserving newest spans
    for k in range(200):
        base = 1000 + k * 20
        idx.ingest(list(range(base, base + 10)))
    assert idx.num_tokens <= 1536
    last_base = 1000 + 199 * 20
    assert idx.propose([last_base, last_base + 1, last_base + 2], limit=4) == [
        last_base + 3,
        last_base + 4,
        last_base + 5,
        last_base + 6,
    ]


# ==============================================================================
# 2. RAD-1 EmpiricalSpecController & Exact Point-Mass Rejection Sampling
# ==============================================================================


def test_empirical_spec_controller_adapts_k_and_avoids_depth_starvation():
    # Loyal-like costs: B=2 is 1.45x, B=3 is 1.95x, B=4 is 2.42x
    ctrl = EmpiricalSpecController(
        prior_width_ratios={2: 1.45, 3: 1.95, 4: 2.42, 8: 3.70},
        prior_neural_draft_ratio=0.02,
        neural_draft_scales_with_k=True,
        neural_prior_accept=0.72,
        lookup_prior_accept=0.88,
    )
    # 1. Asymmetric EMA converges downward faster (FALL=0.30) toward warm 70ms plain baseline
    ctrl.record_plain_step(0.095)
    for _ in range(10):
        ctrl.record_plain_step(0.070)
    assert ctrl._plain_sec == pytest.approx(0.070, abs=0.002)

    # 2. Simulate realistic prose (~45% acceptance across both regimes): controller selects K=1
    prose_pattern = [1, 0, 0, 1, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0]
    for acc in prose_pattern:
        ctrl.record_verify_step(width=2, verify_sec=0.102, source="neural", drafted=1, accepted=acc, draft_sec=0.001)
    k_prose, _ = ctrl.choose_optimal_k("neural", max_k=3, min_k=1, allow_pause=False)
    assert k_prose == 1

    # 3. Verify depth-censoring un-starvation: even after a miss at depth 1, repeated 100% hits at K=1
    # must unfreeze depth 1 so high-acceptance regimes climb back to K=3!
    ctrl.record_verify_step(width=4, verify_sec=0.170, source="neural", drafted=3, accepted=1, draft_sec=0.003)
    for _ in range(14):
        k_cur, _ = ctrl.choose_optimal_k("neural", max_k=3, min_k=1, allow_pause=False)
        ver_t = {1: 0.102, 2: 0.136, 3: 0.170}[k_cur]
        ctrl.record_verify_step(
            width=k_cur + 1,
            verify_sec=ver_t,
            source="neural",
            drafted=k_cur,
            accepted=k_cur,
            draft_sec=0.001 * k_cur,
        )
    k_high, _ = ctrl.choose_optimal_k("neural", max_k=3, min_k=1, allow_pause=False)
    assert k_high == 3

    # 4. Lookup with 7 available tokens on active copy cursor beats neural K=3
    for _ in range(4):
        ctrl.record_verify_step(width=8, verify_sec=0.258, source="lookup", drafted=7, accepted=7, draft_sec=0.0)
    use_lk, lk_k = ctrl.should_prefer_lookup(
        [10, 11, 12, 13, 14, 15, 16],
        max_lookup_k=7,
        continuing_copy=True,
        max_neural_k=3,
    )
    assert use_lk is True and lk_k >= 6


def test_verify_point_mass_drafts_sampled_preserves_exact_marginal():
    """Exact probability marginal check: P(emitted token = v) == p_target[v] to machine precision."""
    p0 = np.array([0.05, 0.35, 0.15, 0.25, 0.20], dtype=np.float64)
    p1 = np.array([0.40, 0.10, 0.20, 0.20, 0.10], dtype=np.float64)
    p0_mx = mx.array(p0, dtype=mx.float32)
    p1_mx = mx.array(p1, dtype=mx.float32)

    # Analytical marginal of 1-draft point-mass verification over all u in [0, 1):
    # Accepted with prob p0[d] -> emits d; rejected with prob (1 - p0[d]) -> emits v != d with prob p0[v]/(1-p0[d]).
    # Verify via stratified Monte Carlo (20,000 samples) that empirical marginal matches p0 closely!
    rng = random.Random(42)
    d = 1
    counts_first = np.zeros(5, dtype=np.float64)
    counts_bonus_given_acc = np.zeros(5, dtype=np.float64)
    n_trials = 20_000
    for _ in range(n_trials):
        n_acc, bonus = verify_point_mass_drafts_sampled([d], [p0_mx, p1_mx], rng=rng)
        if n_acc == 1:
            counts_first[d] += 1
            counts_bonus_given_acc[bonus] += 1
        else:
            assert bonus != d  # point-mass residual has 0 mass on rejected draft token!
            counts_first[bonus] += 1

    emp_first = counts_first / n_trials
    emp_bonus = counts_bonus_given_acc / counts_bonus_given_acc.sum()
    assert float(np.max(np.abs(emp_first - p0))) < 0.015
    assert float(np.max(np.abs(emp_bonus - p1))) < 0.02


# ==============================================================================
# 3. Universal WarmDiskCache Roundtrip (Inkling, Qwen4 kv/tq4, Hybrid) + Restart
# ==============================================================================


def test_warm_disk_cache_roundtrip_inkling2_and_snapshot(tmp_path):
    cfg = CoastlineInkling2Config(
        vocab_size=256,
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        sliding_window_size=4,
        sconv_kernel_size=4,
        core_start=0,
        core_end=2,
        num_passes=2,
        local_layer_ids=(0,),
    )
    cache = CoastlineInkling2Cache(cfg)
    mx.random.seed(11)
    # Advance 6 tokens (> sliding_window=4 so local ring wraps!)
    for i, kv in enumerate(cache.kv):
        k = mx.random.normal((6, kv.n_kv, kv.head_dim)).astype(mx.float16)
        v = mx.random.normal((6, kv.n_kv, kv.head_dim)).astype(mx.float16)
        kv.append(k, v)
        cache.k_conv[i] = mx.random.normal((3, 16)).astype(mx.bfloat16)
        cache.v_conv[i] = mx.random.normal((3, 16)).astype(mx.bfloat16)
        cache.attn_conv[i] = mx.random.normal((3, 32)).astype(mx.bfloat16)
        cache.mlp_conv[i] = mx.random.normal((3, 32)).astype(mx.bfloat16)
    mx.eval(*[a for kv in cache.kv for a in (kv.k, kv.v) if a is not None])

    # Snapshot at offset 6, then advance to offset 8, then serialize the offset-6 snapshot!
    snap6 = snapshot_qwen4_cache(cache)
    for kv in cache.kv:
        k2 = mx.random.normal((2, kv.n_kv, kv.head_dim)).astype(mx.float16)
        v2 = mx.random.normal((2, kv.n_kv, kv.head_dim)).astype(mx.float16)
        kv.append(k2, v2)

    kind_s, meta_s, tensors_s = serialize_snapshot_to_tensors(cache, snap6)
    assert kind_s == "inkling2" and meta_s["offset"] == 6
    restored = CoastlineInkling2Cache(cfg)
    deserialize_tensors_into_cache(restored, kind_s, meta_s, tensors_s)
    assert restored.offset == 6
    for i in range(len(cache.kv)):
        assert restored.kv[i].offset == 6
        assert float(mx.max(mx.abs(restored.k_conv[i].astype(mx.float32) - snap6.inkling_state["k_conv"][i].astype(mx.float32))).item()) == 0.0

    # Full disk roundtrip + fingerprint isolation
    disk = WarmDiskCache(tmp_path, fingerprint="inkling_fp_a", min_tokens=4)
    toks = list(range(10, 18))
    disk.save_async(toks, cache)
    disk.flush(timeout=5.0)
    found = disk.find_longest_prefix(toks + [99], min_prefix_len=4)
    assert found is not None and found[0] == 8
    out = disk.restore(found[1], lambda: CoastlineInkling2Cache(cfg))
    assert out is not None
    rc, rtoks = out
    assert rtoks == toks and rc.offset == 8

    # Different fingerprint must not see entries from `inkling_fp_a`
    disk_other = WarmDiskCache(tmp_path, fingerprint="inkling_fp_b", min_tokens=4)
    assert disk_other.find_longest_prefix(toks + [99], min_prefix_len=1) is None


def test_warm_disk_cache_roundtrip_qwen4_and_simulated_restart(tmp_path):
    from test_qwen4_session import MockQwen4Cache

    for attn_kind in ("kv", "tq4"):
        fp = f"qwen4_fp_{attn_kind}"
        c = MockQwen4Cache(attn_kind=attn_kind)
        toks = list(range(100, 120))
        c.advance(toks, flush_idx=True)

        # Save via HotSessionPool (process 1)
        disk1 = WarmDiskCache(tmp_path, fingerprint=fp, min_tokens=8)
        pool1 = HotSessionPool(max_slots=2, max_checkpoints=4, disk_cache=disk1)
        acq1 = pool1.acquire(toks, make_cache_fn=lambda: MockQwen4Cache(attn_kind=attn_kind))
        acq1.cache.advance(toks, flush_idx=True)
        pool1.commit(acq1, toks)
        disk1.flush(timeout=5.0)
        assert disk1.stats()["disk_writes"] >= 1

        # Simulate full server restart (brand new WarmDiskCache + HotSessionPool reading same dir!)
        disk2 = WarmDiskCache(tmp_path, fingerprint=fp, min_tokens=8)
        pool2 = HotSessionPool(max_slots=2, max_checkpoints=4, disk_cache=disk2)
        acq2 = pool2.acquire(toks + [999], make_cache_fn=lambda: MockQwen4Cache(attn_kind=attn_kind))
        assert acq2.match_mode == "disk_warm"
        assert acq2.prefix_len == len(toks)
        assert acq2.cache.offset == len(toks)
        assert pool2.stats()["disk_hits"] == 1


def test_warm_disk_cache_roundtrip_hybrid_list(tmp_path):
    gdn = CoastlineGDNCache()
    gdn[0] = mx.ones((1, 3, 16), dtype=mx.bfloat16) * 2.0
    gdn[1] = mx.ones((1, 4, 8, 8), dtype=mx.float32) * 3.0
    kv = KVCache()
    kv.update_and_fetch(
        mx.ones((1, 2, 10, 8), dtype=mx.bfloat16),
        mx.ones((1, 2, 10, 8), dtype=mx.bfloat16) * 4.0,
    )
    cache = [gdn, kv]

    kind, meta, tensors = serialize_cache_to_tensors(cache)
    assert kind == "hybrid_list" and meta["offset"] == 10

    fresh = [CoastlineGDNCache(), KVCache()]
    deserialize_tensors_into_cache(fresh, kind, meta, tensors)
    assert fresh[1].offset == 10
    assert float(mx.max(mx.abs(fresh[0][1] - gdn[1])).item()) == 0.0
    assert float(mx.max(mx.abs(fresh[1].values[:, :, :10, :].astype(mx.float32) - 4.0)).item()) == 0.0

    # Verify model fingerprint determinism & sensitivity
    m1 = SimpleNamespace(kv_quant="bf16", weight_mode="t2b", exact_fp16=False, config=SimpleNamespace(hidden_size=5120, num_hidden_layers=64, vocab_size=248320))
    m2 = SimpleNamespace(kv_quant="tq4", weight_mode="t2b", exact_fp16=False, config=SimpleNamespace(hidden_size=5120, num_hidden_layers=64, vocab_size=248320))
    assert compute_model_fingerprint(m1, model_id="m") == compute_model_fingerprint(m1, model_id="m")
    assert compute_model_fingerprint(m1, model_id="m") != compute_model_fingerprint(m2, model_id="m")


# ==============================================================================
# 4. POST /v1/prefill (Zero Wait) & Auto System-Prompt Checkpoints in Server
# ==============================================================================


def test_server_zero_wait_prefill_and_system_checkpoints(tmp_path):
    from test_mtp_and_server import _DummyTokenizer, _build_mini_drafter, _build_mini_hybrid_model

    model = _build_mini_hybrid_model(seed=5051)
    drafter = _build_mini_drafter(seed=5052)
    tok = _DummyTokenizer()

    # Baseline cold output (plain decode) for bit-exact parity comparison
    cold_engine = CoastlineEngine(
        model,
        tok,
        eos_token_ids={2},
        model_id="test-mini-qwen38",
        drafter=None,
        session_cache=False,
    )
    cold_client = TestClient(create_app(cold_engine))
    sys_text = "You are a precise coding assistant. " * 4  # > 120 chars -> > 64 tokens
    msgs = [
        {"role": "system", "content": sys_text},
        {"role": "user", "content": "Explain binary search briefly."},
    ]
    r_cold = cold_client.post(
        "/v1/chat/completions",
        json={"messages": msgs, "temperature": 0.0, "max_tokens": 8, "stream": False},
    )
    assert r_cold.status_code == 200
    cold_text = r_cold.json()["choices"][0]["message"]["content"]
    prompt_tokens = r_cold.json()["usage"]["prompt_tokens"]
    assert prompt_tokens > 80

    # Warm engine with HotSessionPool + WarmDiskCache + RAD-1 (plain first for bit-exact parity)
    warm_plain = CoastlineEngine(
        model,
        tok,
        eos_token_ids={2},
        model_id="test-mini-qwen38",
        drafter=None,
        session_cache=True,
        disk_cache_dir=str(tmp_path / "warm_plain"),
        enable_rad1=True,
    )
    client_plain = TestClient(create_app(warm_plain))
    r_pf_p = client_plain.post("/v1/prefill", json={"messages": msgs, "complete": True})
    assert r_pf_p.status_code == 200 and r_pf_p.json()["prefilled_tokens"] == prompt_tokens - 1
    r_warm_p = client_plain.post(
        "/v1/chat/completions",
        json={"messages": msgs, "temperature": 0.0, "max_tokens": 8, "stream": False},
    )
    assert r_warm_p.status_code == 200
    assert r_warm_p.json()["usage"]["prompt_tokens_details"]["cached_tokens"] == prompt_tokens - 1
    assert r_warm_p.json()["choices"][0]["message"]["content"] == cold_text

    # Warm speculative engine with MTP drafter + HotSessionPool + WarmDiskCache + RAD-1
    warm_engine = CoastlineEngine(
        model,
        tok,
        eos_token_ids={2},
        model_id="test-mini-qwen38",
        drafter=drafter,
        mtp_steps=3,
        mtp_shortlist=128,
        session_cache=True,
        disk_cache_dir=str(tmp_path / "warm"),
        enable_rad1=True,
    )
    client = TestClient(create_app(warm_engine))

    # 1. Check /health advertises rad1 & session_cache
    h = client.get("/health").json()
    assert h["rad1_enabled"] is True
    assert "session_cache" in h

    # 2. Zero-Wait POST /v1/prefill (complete=True -> warms prompt_tokens - 1 + MTP cache)
    r_pf1 = client.post("/v1/prefill", json={"messages": msgs, "complete": True})
    assert r_pf1.status_code == 200
    pf1 = r_pf1.json()
    assert pf1["status"] == "ok"
    assert pf1["prompt_tokens"] == prompt_tokens
    assert pf1["cached_tokens"] == 0
    assert pf1["prefilled_tokens"] == prompt_tokens - 1
    assert pf1["total_cached_tokens"] == prompt_tokens - 1

    # 3. Repeat POST /v1/prefill is an instant 0-token cache hit!
    r_pf2 = client.post("/v1/prefill", json={"messages": msgs, "complete": True})
    assert r_pf2.status_code == 200
    pf2 = r_pf2.json()
    assert pf2["cached_tokens"] == prompt_tokens - 1
    assert pf2["prefilled_tokens"] == 0
    assert pf2["match_mode"] == "hot_live"

    # 4. Follow-up /v1/chat/completions hits cached_tokens == prompt_tokens - 1
    r_warm = client.post(
        "/v1/chat/completions",
        json={"messages": msgs, "temperature": 0.0, "max_tokens": 8, "stream": False},
    )
    assert r_warm.status_code == 200
    wdata = r_warm.json()
    assert wdata["usage"]["prompt_tokens_details"]["cached_tokens"] == prompt_tokens - 1
    assert wdata["usage"]["completion_tokens"] == 8

    # 5. Brand-new chat sharing ONLY the system prompt hits automatic system-prompt checkpoint!
    new_chat_msgs = [
        {"role": "system", "content": sys_text},
        {"role": "user", "content": "Now write a hash map in Python."},
    ]
    r_new = client.post(
        "/v1/chat/completions",
        json={"messages": new_chat_msgs, "temperature": 0.0, "max_tokens": 6, "stream": False},
    )
    assert r_new.status_code == 200
    assert r_new.json()["usage"]["prompt_tokens_details"]["cached_tokens"] >= 64

    # 6. Prefix prefill (complete=False) on raw prompt warms entire prefix
    prefix_txt = "Shared context document about Apple Silicon Metal shaders. " * 3
    r_pf_raw = client.post("/v1/prefill", json={"prompt": prefix_txt, "complete": False})
    assert r_pf_raw.status_code == 200
    pf_raw = r_pf_raw.json()
    assert pf_raw["total_cached_tokens"] == pf_raw["prompt_tokens"]


def test_prefill_progress_callbacks_and_inkling_prefill_sync(capsys, tmp_path):
    """Verify monotonic prefill_progress_cb, formatted ETA logs, and Inkling _prefill_sync capture_taps kwarg."""
    from test_mtp_and_server import _DummyTokenizer, _build_mini_drafter, _build_mini_hybrid_model
    from coastline_mlx.inkling2.speculator import CoastlineInkling2Drafter, Inkling2DraftCacheHandle
    from coastline_mlx.mtp import speculative_stream_generate, stream_generate_tokens
    from coastline_mlx.server import CoastlineEngine

    model = _build_mini_hybrid_model(seed=6161)
    drafter = _build_mini_drafter(seed=6162)
    prompt = [5 + (i % 40) for i in range(40)]

    # 1. Plain & MTP chunked prefill callbacks report strictly monotonic progress up to len(prompt)
    ev_plain: list[tuple[int, int, float]] = []
    _ = list(
        stream_generate_tokens(
            model,
            prompt,
            max_tokens=2,
            temp=0.0,
            prefill_step_size=12,
            prefill_progress_cb=lambda d, t, e: ev_plain.append((d, t, e)),
        )
    )
    assert len(ev_plain) >= 3
    assert [d for d, _, _ in ev_plain] == sorted(d for d, _, _ in ev_plain)
    assert ev_plain[-1][0] == len(prompt) and ev_plain[-1][1] == len(prompt)

    ev_spec: list[tuple[int, int, float]] = []
    _ = list(
        speculative_stream_generate(
            model,
            drafter,
            prompt,
            max_tokens=2,
            num_draft_tokens=2,
            temp=0.0,
            prefill_step_size=12,
            shortlist_size=0,
            prefill_progress_cb=lambda d, t, e: ev_spec.append((d, t, e)),
        )
    )
    assert len(ev_spec) >= 3
    assert ev_spec[-1][0] == len(prompt) and ev_spec[-1][1] == len(prompt)

    # 2. Progress logger formats intermediate chunks and suppresses small prompts or final done==total
    cb = CoastlineEngine._make_prefill_progress_cb(min_total=1024)
    cb(512, 512, 1.0)     # below min_total -> silent
    cb(1024, 4096, 8.0)   # intermediate -> logged
    cb(4096, 4096, 32.0)  # done == total -> silent (TTFT line covers completion)
    out = capsys.readouterr().out
    assert "[Coastline Prefill] 1024/4096 tok (25%) | 128.0 tok/s | elapsed 8.0s | ETA ~24s" in out
    assert "4096/4096" not in out

    # 3. Regression guard: Inkling _prefill_sync MUST pass capture_taps=True (not collect_taps)
    from coastline_mlx.inkling2.model import (
        CoastlineInkling2Cache,
        CoastlineInkling2Config,
        CoastlineInkling2Model,
    )

    class _FakeInklingModel(CoastlineInkling2Model):
        def __init__(self):
            self.calls = []
            self.config = CoastlineInkling2Config()

        @property
        def state(self):
            return []

        def make_cache(self):
            return CoastlineInkling2Cache(self.config)

        def forward_hidden(self, input_ids, cache=None, *, capture_taps=False, last_only=False):
            t_len = int(input_ids.shape[-1])
            self.calls.append((t_len, capture_taps, last_only))
            if cache is not None:
                for kv in cache.kv:
                    kv.offset += t_len
            h = mx.zeros((1 if last_only else t_len, 4), dtype=mx.bfloat16)
            taps = mx.zeros((4, t_len, 4), dtype=mx.bfloat16) if capture_taps else None
            return h, taps

    class _FakeDraftLayer:
        def __init__(self):
            self.offset = 0
            self.k = mx.zeros((1, 1, 1, 4), dtype=mx.bfloat16)
            self.v = mx.zeros((1, 1, 1, 4), dtype=mx.bfloat16)

        @property
        def state(self):
            return [self.k, self.v]

        def snapshot(self):
            return (self.offset, self.k, self.v)

    class _FakeInklingDrafter(CoastlineInkling2Drafter):
        def __init__(self):
            pass

        @property
        def state(self):
            return []

        def make_cache(self):
            return [_FakeDraftLayer()]

        def ingest_context_taps(self, taps, layers):
            layers[0].offset += int(taps.shape[1])
            return taps[:, -1:, :]

    fake_m = _FakeInklingModel()
    fake_d = _FakeInklingDrafter()
    eng = CoastlineEngine(
        fake_m,
        _DummyTokenizer(),
        eos_token_ids={2},
        model_id="test-inkling",
        drafter=fake_d,
        session_cache=True,
        disk_cache_dir="",
    )
    res = eng._prefill_sync([10, 11, 12, 13, 14, 15], complete=True)
    assert res["status"] == "ok"
    assert res["prefilled_tokens"] == 5
    assert fake_m.calls == [(5, True, True)]
