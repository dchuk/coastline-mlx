"""Pure-MLX tests for exact GDN rollback, shortlist stochastic rejection, MTP modes & OpenAI server."""

from __future__ import annotations

import json
import sys
from typing import List

import mlx.core as mx
import numpy as np
import pytest
from fastapi.testclient import TestClient

from coastline_mlx.layers import CoastlineQuantEmbedding, CoastlineQuantLinear, CoastlineQuantLMHead
from coastline_mlx.model import (
    CoastlineGDNCache,
    CoastlineQwen38Config,
    CoastlineQwen38Model,
    rollback_hybrid_cache,
)
from coastline_mlx.mtp import (
    CoastlineMTPDrafter,
    SpeculativeStats,
    exact_shortlist_rejection_step,
    shortlist_tiles_to_row_ids,
    speculative_stream_generate,
    stream_generate_tokens,
)
from coastline_mlx.server import CoastlineEngine, create_app


def _make_random_linear(m: int, n: int, bpw: float = 1.75, seed: int = 0) -> CoastlineQuantLinear:
    mx.random.seed(seed)
    bpb = 56 if round(bpw, 3) == 1.750 else 64
    raw = mx.random.randint(0, 256, ((m * n) // 256, bpb), dtype=mx.uint8)
    lut = (mx.random.normal((4096,)) * 0.15).astype(mx.float16)
    alpha = mx.random.uniform(0.5, 1.5, (m,)).astype(mx.float16)
    return CoastlineQuantLinear.from_raw_packed(raw, lut, alpha, m, n, bpw=bpw, repack_mode="soa")


def _build_mini_hybrid_model(seed: int = 1234) -> CoastlineQwen38Model:
    cfg = CoastlineQwen38Config(
        vocab_size=512,
        hidden_size=512,
        intermediate_size=512,
        num_hidden_layers=4,
        num_attention_heads=8,
        num_key_value_heads=4,
        head_dim=64,
        partial_rotary_factor=0.25,
        full_attention_interval=4,
        linear_conv_kernel_dim=4,
        linear_key_head_dim=32,
        linear_value_head_dim=32,
        linear_num_key_heads=8,
        linear_num_value_heads=16,
        rms_norm_eps=1e-6,
        rope_theta=10_000_000.0,
    )
    model = CoastlineQwen38Model(cfg, use_dual_gemv=True)
    mx.random.seed(seed)

    emb_raw = mx.random.randint(0, 256, (cfg.vocab_size * (cfg.hidden_size // 256), 56), dtype=mx.uint8)
    emb_lut = (mx.random.normal((4096,)) * 0.1).astype(mx.float16)
    emb_alpha = mx.random.uniform(0.5, 1.5, (cfg.vocab_size,)).astype(mx.float16)
    model.embed_tokens = CoastlineQuantEmbedding(
        emb_raw, emb_lut, emb_alpha, cfg.vocab_size, cfg.hidden_size, bpw=1.75
    )

    hd_raw = mx.random.randint(0, 256, ((cfg.vocab_size * cfg.hidden_size) // 256, 64), dtype=mx.uint8)
    hd_lut = (mx.random.normal((4096,)) * 0.1).astype(mx.float16)
    hd_alpha = mx.random.uniform(0.5, 1.5, (cfg.vocab_size,)).astype(mx.float16)
    model.lm_head = CoastlineQuantLMHead.from_raw_packed(
        hd_raw, hd_lut, hd_alpha, cfg.vocab_size, cfg.hidden_size, bpw=2.0, repack_mode="soa", n_vocab_blocks=1
    )

    s = seed + 10
    for lyr in model.layers:
        lyr.input_layernorm.load_raw_weight((mx.random.normal((cfg.hidden_size,)) * 0.05).astype(mx.bfloat16))
        lyr.post_attention_layernorm.load_raw_weight((mx.random.normal((cfg.hidden_size,)) * 0.05).astype(mx.bfloat16))
        if lyr.is_linear:
            gdn = lyr.linear_attn
            gdn.in_proj_qkv = _make_random_linear(gdn.conv_dim, cfg.hidden_size, seed=s); s += 1
            gdn.in_proj_z = _make_random_linear(gdn.value_dim, cfg.hidden_size, seed=s); s += 1
            gdn.in_proj_b = _make_random_linear(gdn.num_v_heads, cfg.hidden_size, seed=s); s += 1
            gdn.in_proj_a = _make_random_linear(gdn.num_v_heads, cfg.hidden_size, seed=s); s += 1
            gdn.out_proj = _make_random_linear(cfg.hidden_size, gdn.value_dim, seed=s); s += 1
            gdn.set_conv_weight((mx.random.normal((gdn.conv_dim, 1, 4)) * 0.1).astype(mx.bfloat16))
            gdn.A_log = mx.random.uniform(-2.0, 0.5, (gdn.num_v_heads,)).astype(mx.float32)
            gdn.dt_bias = mx.random.uniform(-1.0, 1.0, (gdn.num_v_heads,)).astype(mx.float32)
            gdn.norm.weight = (1.0 + mx.random.normal((gdn.head_v_dim,)) * 0.05).astype(mx.bfloat16)
        else:
            attn = lyr.self_attn
            attn.q_proj = _make_random_linear(cfg.num_attention_heads * cfg.head_dim * 2, cfg.hidden_size, seed=s); s += 1
            attn.k_proj = _make_random_linear(cfg.num_key_value_heads * cfg.head_dim, cfg.hidden_size, seed=s); s += 1
            attn.v_proj = _make_random_linear(cfg.num_key_value_heads * cfg.head_dim, cfg.hidden_size, seed=s); s += 1
            attn.o_proj = _make_random_linear(cfg.hidden_size, cfg.num_attention_heads * cfg.head_dim, seed=s); s += 1
            attn.q_norm.load_raw_weight((mx.random.normal((cfg.head_dim,)) * 0.05).astype(mx.bfloat16))
            attn.k_norm.load_raw_weight((mx.random.normal((cfg.head_dim,)) * 0.05).astype(mx.bfloat16))

        lyr.mlp.gate_proj = _make_random_linear(cfg.intermediate_size, cfg.hidden_size, seed=s); s += 1
        lyr.mlp.up_proj = _make_random_linear(cfg.intermediate_size, cfg.hidden_size, seed=s); s += 1
        lyr.mlp.down_proj = _make_random_linear(cfg.hidden_size, cfg.intermediate_size, seed=s); s += 1

    model.norm.load_raw_weight((mx.random.normal((cfg.hidden_size,)) * 0.05).astype(mx.bfloat16))
    mx.eval(model.parameters())
    return model


def _build_mini_drafter(seed: int = 999) -> CoastlineMTPDrafter:
    mx.random.seed(seed)
    cfg = {
        "hidden_size": 512,
        "intermediate_size": 512,
        "num_attention_heads": 8,
        "num_key_value_heads": 4,
        "head_dim": 64,
        "partial_rotary_factor": 0.25,
        "rope_theta": 10_000_000.0,
        "rms_norm_eps": 1e-6,
        "mtp_num_hidden_layers": 1,
    }
    drafter = CoastlineMTPDrafter(cfg)
    mx.eval(drafter.parameters())
    return drafter


@pytest.mark.parametrize("n_accepted", [0, 1, 2, 3, 4])
def test_exact_gdn_and_kv_rollback_parity(n_accepted: int):
    model = _build_mini_hybrid_model(seed=2026)
    prefix = mx.array([[1 + (i * 17) % 500 for i in range(16)]], dtype=mx.int32)
    verify_block = mx.array([[50, 101, 202, 303, 404]], dtype=mx.int32)
    next_tok = mx.array([[77]], dtype=mx.int32)

    cache_a = model.make_cache()
    _ = model(prefix, cache=cache_a, last_only=True)
    lg_ver, h_ver = model(verify_block, cache=cache_a, last_only=False, return_hidden=True, capture_snapshots=True)
    mx.eval(lg_ver, h_ver, [c.state for c in cache_a])
    rollback_hybrid_cache(cache_a, n_accepted=n_accepted, num_draft_tokens=4)
    mx.eval([c.state for c in cache_a])

    for c in cache_a:
        if isinstance(c, CoastlineGDNCache):
            assert c.ssm_snapshots is None and c.conv_history is None

    cache_b = model.make_cache()
    _ = model(prefix, cache=cache_b, last_only=True)
    for t in range(n_accepted + 1):
        _ = model(verify_block[:, t : t + 1], cache=cache_b, last_only=True)
    mx.eval([c.state for c in cache_b])

    expected_len = 16 + n_accepted + 1
    for ca, cb in zip(cache_a, cache_b):
        if isinstance(ca, CoastlineGDNCache):
            assert float(mx.max(mx.abs(ca[0].astype(mx.float32) - cb[0].astype(mx.float32))).item()) < 1e-5
            assert float(mx.max(mx.abs(ca[1].astype(mx.float32) - cb[1].astype(mx.float32))).item()) < 1e-5
        else:
            assert ca.offset == expected_len and cb.offset == expected_len

    out_a = model(next_tok, cache=cache_a, last_only=True)
    out_b = model(next_tok, cache=cache_b, last_only=True)
    mx.eval(out_a, out_b)
    assert int(mx.argmax(out_a[0, 0]).item()) == int(mx.argmax(out_b[0, 0]).item())


def test_stochastic_shortlist_rejection_exact_marginal():
    rng = np.random.default_rng(2026)
    V = 256
    tids = mx.array([0, 1, 5, 10], dtype=mx.uint32)
    row_ids = shortlist_tiles_to_row_ids(tids)
    row_ids_np = np.asarray(row_ids)
    in_sl = np.zeros(V, dtype=bool)
    in_sl[row_ids_np] = True

    p_in = rng.exponential(1.0, size=int(in_sl.sum())).astype(np.float64)
    p_in = 0.70 * (p_in / p_in.sum())
    p_out = rng.exponential(1.0, size=int((~in_sl).sum())).astype(np.float64)
    p_out = 0.30 * (p_out / p_out.sum())
    p_tgt_np = np.zeros(V, dtype=np.float64)
    p_tgt_np[in_sl] = p_in
    p_tgt_np[~in_sl] = p_out
    p_tgt_np /= p_tgt_np.sum()

    q_sl_np = rng.exponential(1.0, size=len(row_ids_np)).astype(np.float64)
    q_sl_np /= q_sl_np.sum()

    p_tgt = mx.array(p_tgt_np.astype(np.float32))
    q_sl = mx.array(q_sl_np.astype(np.float32))
    mx.eval(p_tgt, q_sl, row_ids)

    marginal = np.zeros(V, dtype=np.float64)
    for slot_idx, global_tok in enumerate(row_ids_np.tolist()):
        qd = float(q_sl[slot_idx].item())
        pt = float(p_tgt[global_tok].item())
        acc_p = min(1.0, pt / max(qd, 1e-30))
        marginal[global_tok] += qd * acc_p
        if acc_p < 1.0:
            accepted, res_probs = exact_shortlist_rejection_step(
                p_tgt, q_sl, row_ids, draft_token=global_tok, draft_slot_idx=slot_idx, u=1.0
            )
            assert not accepted and res_probs is not None
            mx.eval(res_probs)
            marginal += qd * (1.0 - acc_p) * np.asarray(res_probs, dtype=np.float64)

    assert float(np.sum(np.abs(marginal - p_tgt_np))) < 1e-5
    assert float(np.max(np.abs(marginal - p_tgt_np))) < 1e-6


def test_mini_model_shortlist_and_dynamic_k_modes():
    model = _build_mini_hybrid_model(seed=3031)
    drafter = _build_mini_drafter(seed=3032)
    pids = [5, 17, 42, 99, 128, 250, 310]

    ref_ids = [st.token for st in stream_generate_tokens(model, pids, max_tokens=20, temp=0.0)]
    for mode in ("fixed", "two_stage", "per_step"):
        st_out = SpeculativeStats()
        got_ids = [
            st.token
            for st in speculative_stream_generate(
                model,
                drafter,
                pids,
                max_tokens=20,
                num_draft_tokens=5,
                temp=0.0,
                shortlist_size=128,
                dynamic_mode=mode,
                conf_threshold=0.5,
                k_min=2,
                k_max=5,
                stats_out=st_out,
            )
        ]
        assert got_ids == ref_ids


class _DummyTokenizer:
    """Minimal deterministic tokenizer over vocab [0, 512) for server unit tests."""

    bos_token_id = 1
    eos_token_id = 2
    chat_template = None

    def encode(self, text: str, add_special_tokens: bool = False) -> List[int]:
        return [10 + (ord(c) % 480) for c in text] or [10]

    def decode(self, ids: List[int], skip_special_tokens: bool = True) -> str:
        return "".join(f"w{int(i)} " for i in ids)


def test_openai_server_endpoints_and_sse():
    assert "torch" not in sys.modules
    model = _build_mini_hybrid_model(seed=4041)
    drafter = _build_mini_drafter(seed=4042)
    tok = _DummyTokenizer()
    engine = CoastlineEngine(
        model,
        tok,
        eos_token_ids={2},
        model_id="inductiveML/Coastline-Qwen3.8-27B-1.77bit",
        drafter=drafter,
        mtp_steps=3,
        mtp_shortlist=128,
        mtp_dynamic="fixed",
    )
    app = create_app(engine)
    client = TestClient(app)

    # 1. /health
    r_health = client.get("/health")
    assert r_health.status_code == 200
    hdata = r_health.json()
    assert hdata["status"] == "ok" and hdata["mtp_enabled"] is True

    # 2. /v1/models
    r_models = client.get("/v1/models")
    assert r_models.status_code == 200
    mdata = r_models.json()
    assert mdata["object"] == "list"
    assert mdata["data"][0]["id"] == "inductiveML/Coastline-Qwen3.8-27B-1.77bit"

    # 3. Non-streaming /v1/chat/completions
    r_chat = client.post(
        "/v1/chat/completions",
        json={
            "model": "inductiveML/Coastline-Qwen3.8-27B-1.77bit",
            "messages": [{"role": "user", "content": "hello world"}],
            "temperature": 0.0,
            "max_tokens": 10,
            "stream": False,
        },
    )
    assert r_chat.status_code == 200
    assert "X-Coastline-TPS" in r_chat.headers
    cdata = r_chat.json()
    assert cdata["object"] == "chat.completion"
    assert cdata["usage"]["completion_tokens"] == 10
    non_stream_text = cdata["choices"][0]["message"]["content"]
    assert len(non_stream_text) > 0

    # 4. Streaming SSE /v1/chat/completions
    stream_chunks: List[str] = []
    saw_done = False
    saw_usage = False
    with client.stream(
        "POST",
        "/v1/chat/completions",
        json={
            "model": "inductiveML/Coastline-Qwen3.8-27B-1.77bit",
            "messages": [{"role": "user", "content": "hello world"}],
            "temperature": 0.0,
            "max_tokens": 10,
            "stream": True,
            "stream_options": {"include_usage": True},
        },
    ) as resp:
        assert resp.status_code == 200
        for line in resp.iter_lines():
            if not line or not line.startswith("data: "):
                continue
            payload = line[6:]
            if payload == "[DONE]":
                saw_done = True
                break
            obj = json.loads(payload)
            if obj.get("usage"):
                saw_usage = True
                assert obj["usage"]["completion_tokens"] == 10
            if obj["choices"]:
                delta = obj["choices"][0].get("delta", {})
                if "content" in delta:
                    stream_chunks.append(delta["content"])
    assert saw_done and saw_usage
    assert "".join(stream_chunks) == non_stream_text

    # 5. Stop string support
    first_tok_str = non_stream_text.split()[0]
    r_stop = client.post(
        "/v1/chat/completions",
        json={
            "messages": [{"role": "user", "content": "hello world"}],
            "temperature": 0.0,
            "max_tokens": 10,
            "stop": [first_tok_str],
            "stream": False,
        },
    )
    assert r_stop.status_code == 200
    assert r_stop.json()["choices"][0]["finish_reason"] == "stop"
    assert first_tok_str not in r_stop.json()["choices"][0]["message"]["content"]

    # 6. Raw /v1/completions (non-stream + stream)
    r_cmpl = client.post(
        "/v1/completions",
        json={"prompt": "test prompt", "max_tokens": 6, "temperature": 0.0, "stream": False},
    )
    assert r_cmpl.status_code == 200
    assert r_cmpl.json()["object"] == "text_completion"
    assert r_cmpl.json()["usage"]["completion_tokens"] == 6


def test_engine_create_from_loader_pins_load_warmup_and_inference_thread():
    """Verify `CoastlineEngine.create_from_loader` loads, warms up, and generates on the same worker thread."""
    import threading

    main_tid = threading.get_ident()
    seen_tids = {}

    def _loader():
        seen_tids["load"] = threading.get_ident()
        model = _build_mini_hybrid_model(seed=5051)
        drafter = _build_mini_drafter(seed=5052)
        return model, drafter, _DummyTokenizer(), {2}

    engine = CoastlineEngine.create_from_loader(
        _loader,
        warmup=True,
        model_id="inductiveML/Coastline-Qwen3.8-27B-1.77bit",
        mtp_steps=3,
        mtp_shortlist=128,
        mtp_dynamic="fixed",
    )
    assert seen_tids["load"] != main_tid

    orig_gen = engine._generate_sync

    def _wrapped_gen(*args, **kwargs):
        seen_tids["infer"] = threading.get_ident()
        return orig_gen(*args, **kwargs)

    engine._generate_sync = _wrapped_gen  # type: ignore[method-assign]
    client = TestClient(create_app(engine))
    resp = client.post(
        "/v1/chat/completions",
        json={"messages": [{"role": "user", "content": "hello"}], "max_tokens": 6, "temperature": 0.0},
    )
    assert resp.status_code == 200
    assert seen_tids["infer"] == seen_tids["load"]
