"""Unit and numerical parity tests for LoyalAI/loyal-6gb Metal kernels, model blocks, and presence_penalty."""

from __future__ import annotations

import numpy as np
import pytest
import mlx.core as mx

from coastline_mlx.loyal.gguf_loader import is_loyal_gguf_source
from coastline_mlx.loyal.kernels import (
    fused_add_rmsnorm_wht1024_signs,
    fused_attn_gate_wht1024_signs,
    fused_gdn_norm_gate_wht1024_signs,
    fused_rmsnorm_wht1024_signs,
    fused_swiglu_wht1024_signs,
    q2k_embed_gather,
    q3k_lm_head_gemv,
    q3k_q4nib_lm_head_gemv,
    q3k_soa32_lm_head_gemv,
    repack_q3k_aligned,
    repack_q3k_soa32,
    repack_q3k_to_q4nib_soa32,
    repack_tq1_raw_to_t2b_u4,
    repack_tq1_raw_to_tq1_u4,
    t2b_linear,
    t2b_pack_cols,
    tq1_linear,
)
from coastline_mlx.mtp import _apply_presence_penalty, sample_next_token


# ==============================================================================
# Exact CPU Reference Implementations (GGUF TQ1_0, Q2_K, Q3_K, Sylvester WHT)
# ==============================================================================


def _dequant_tq1_cpu(raw_u8: np.ndarray) -> np.ndarray:
    """Bit-exact reference dequantization matching llama.cpp `dequantize_row_tq1_0`."""
    m, nb, _ = raw_u8.shape
    out = np.zeros((m, nb, 256), dtype=np.float32)
    pow3 = np.array([1, 3, 9, 27, 81], dtype=np.uint16)

    for row in range(m):
        for ib in range(nb):
            blk = raw_u8[row, ib]
            d = float(np.frombuffer(blk[52:54].tobytes(), dtype=np.float16)[0])
            u = np.zeros(256, dtype=np.int32)
            for l in range(32):
                b = int(blk[l])
                for n in range(5):
                    q = (b * int(pow3[n])) & 0xFF
                    u[n * 32 + l] = ((q * 3) >> 8) - 1
            for l in range(16):
                b = int(blk[32 + l])
                for n in range(5):
                    q = (b * int(pow3[n])) & 0xFF
                    u[160 + n * 16 + l] = ((q * 3) >> 8) - 1
            for l in range(4):
                b = int(blk[48 + l])
                for n in range(4):
                    q = (b * int(pow3[n])) & 0xFF
                    u[240 + n * 4 + l] = ((q * 3) >> 8) - 1
            out[row, ib] = u.astype(np.float32) * d
    return out.reshape(m, nb * 256)


def _dequant_q2k_cpu(raw_u8: np.ndarray) -> np.ndarray:
    """Bit-exact reference dequantization matching llama.cpp `dequantize_row_q2_K`."""
    m, nb, _ = raw_u8.shape
    out = np.zeros((m, nb, 256), dtype=np.float32)
    for row in range(m):
        for ib in range(nb):
            blk = raw_u8[row, ib]
            d = float(np.frombuffer(blk[80:82].tobytes(), dtype=np.float16)[0])
            dmin = float(np.frombuffer(blk[82:84].tobytes(), dtype=np.float16)[0])
            scales = blk[:16]
            qs = blk[16:80]
            y = out[row, ib]
            p = 0
            is_idx = 0
            for nh in range(2):
                q = qs[nh * 32 : (nh + 1) * 32]
                for j in range(4):
                    sh = j * 2
                    sc = int(scales[is_idx]); is_idx += 1
                    dl = d * (sc & 0xF); ml = dmin * (sc >> 4)
                    for l in range(16):
                        y[p] = dl * ((int(q[l]) >> sh) & 3) - ml; p += 1
                    sc = int(scales[is_idx]); is_idx += 1
                    dl = d * (sc & 0xF); ml = dmin * (sc >> 4)
                    for l in range(16):
                        y[p] = dl * ((int(q[l + 16]) >> sh) & 3) - ml; p += 1
    return out.reshape(m, nb * 256)


def _wht1024_cpu(x: np.ndarray) -> np.ndarray:
    """Normalized 1024-dim Sylvester Walsh-Hadamard transform along last axis."""
    orig = x.shape
    y = x.astype(np.float64).reshape(-1, 1024).copy()
    h = 1
    while h < 1024:
        y = y.reshape(-1, 1024 // (2 * h), 2, h)
        a = y[:, :, 0, :].copy()
        b = y[:, :, 1, :].copy()
        y[:, :, 0, :] = a + b
        y[:, :, 1, :] = a - b
        y = y.reshape(-1, 1024)
        h *= 2
    return (y / 32.0).reshape(orig).astype(np.float32)


def _make_random_tq1(m: int, k: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    nb = k // 256
    raw = rng.integers(0, 243, size=(m, nb, 54), dtype=np.uint8)
    raw[:, :, 48:52] = rng.integers(0, 81, size=(m, nb, 4), dtype=np.uint8)
    d = rng.uniform(0.01, 0.25, size=(m, nb)).astype(np.float16)
    raw[:, :, 52:54] = np.frombuffer(d.tobytes(), dtype=np.uint8).reshape(m, nb, 2)
    return raw


# ==============================================================================
# 1. Ternary TQ1_0 Repack + GEMV + Small-B (B=1..5) + Prefill (B>5) Parity
# ==============================================================================


@pytest.mark.parametrize("n_tok", [1, 2, 3, 4, 5, 6, 7, 8, 13, 16, 17, 32, 37, 64, 72, 80])
def test_t2b_linear_parity_all_batch_sizes(n_tok: int):
    # Use odd M32 (96 = 3 * 32) to also exercise odd-tile bounds in 64x16 / 64x32 MMA kernels!
    m, k = 96, 1024
    nb = k // 256
    raw = _make_random_tq1(m, k, seed=10 + n_tok)
    w_ref = _dequant_tq1_cpu(raw)

    q_u4, d_f16 = repack_tq1_raw_to_t2b_u4(mx.array(raw), m, k)
    rng = np.random.default_rng(100 + n_tok)
    x_np = (rng.standard_normal((1, n_tok, k)) * 0.05).astype(np.float16)
    x_mx = mx.array(x_np)
    xsum25 = mx.sum(x_mx.astype(mx.float32).reshape(1, n_tok, nb, 256), axis=-1) * 2.5

    y_mx = t2b_linear(x_mx, xsum25, q_u4, d_f16, out_dtype=mx.float32)
    mx.eval(y_mx)
    y_ref = x_np.astype(np.float32) @ w_ref.T
    max_abs = float(np.max(np.abs(np.asarray(y_mx) - y_ref)))
    tol = 1e-4 if 6 <= n_tok <= 72 else (1e-3 if n_tok > 72 else 2e-2)
    assert max_abs < tol, f"t2b_linear n_tok={n_tok} max_abs={max_abs}"

    # Verify B=2 exact 0-ULP match with B=1 on column 0
    if n_tok == 2:
        y0_b1 = t2b_linear(x_mx[:, :1, :], xsum25[:, :1, :], q_u4, d_f16, out_dtype=mx.float32)
        mx.eval(y0_b1)
        assert float(mx.max(mx.abs(y_mx[:, :1, :] - y0_b1)).item()) == 0.0


@pytest.mark.parametrize("n_tok", [1, 2, 4, 9])
def test_tq1_linear_parity_all_batch_sizes(n_tok: int):
    m, k = 128, 1024
    nb = k // 256
    raw = _make_random_tq1(m, k, seed=20 + n_tok)
    w_ref = _dequant_tq1_cpu(raw)

    qs_u4, qh_u1, d_f16 = repack_tq1_raw_to_tq1_u4(mx.array(raw), m, k)
    rng = np.random.default_rng(200 + n_tok)
    x_np = (rng.standard_normal((1, n_tok, k)) * 0.05).astype(np.float16)
    x_mx = mx.array(x_np)
    xsum25 = mx.sum(x_mx.astype(mx.float32).reshape(1, n_tok, nb, 256), axis=-1) * 2.5

    y_mx = tq1_linear(x_mx, xsum25, qs_u4, qh_u1, d_f16, out_dtype=mx.float32)
    mx.eval(y_mx)
    y_ref = x_np.astype(np.float32) @ w_ref.T
    max_abs = float(np.max(np.abs(np.asarray(y_mx) - y_ref)))
    assert max_abs < 2e-2, f"tq1_linear n_tok={n_tok} max_abs={max_abs}"


# ==============================================================================
# 2. Fused Prism WHT-1024 + Signs + Packed Small-B Output Parity
# ==============================================================================


@pytest.mark.parametrize("n_tok", [1, 2, 3, 4])
def test_fused_wht1024_and_packed_t2b_parity(n_tok: int):
    d = 2048
    rng = np.random.default_rng(300 + n_tok)
    x_np = rng.standard_normal((1, n_tok, d)).astype(np.float32)
    r_np = rng.standard_normal((1, n_tok, d)).astype(np.float32)
    w_np = rng.uniform(0.5, 1.5, size=(d,)).astype(np.float32)
    signs_np = rng.choice([-1.0, 1.0], size=(d,)).astype(np.float32)
    eps = 1e-6

    # 1. fused_rmsnorm_wht1024_signs (standard layout)
    rot, xs, norm = fused_rmsnorm_wht1024_signs(mx.array(x_np), mx.array(w_np), mx.array(signs_np), eps=eps)
    mx.eval(rot, xs, norm)
    inv_rms = 1.0 / np.sqrt(np.mean(x_np * x_np, axis=-1, keepdims=True) + eps)
    ref_norm = x_np * inv_rms * w_np
    ref_rot = (_wht1024_cpu(ref_norm) * signs_np).astype(np.float16)
    assert float(np.max(np.abs(np.asarray(rot).astype(np.float32) - ref_rot.astype(np.float32)))) < 5e-3
    assert float(np.max(np.abs(np.asarray(norm).astype(np.float32) - ref_norm))) < 5e-3

    # 2. fused_add_rmsnorm_wht1024_signs with direct pack_b -> t2b_linear(x_is_packed=True)
    pack_b = t2b_pack_cols(n_tok)
    h_unp, rot_unp, xs_unp = fused_add_rmsnorm_wht1024_signs(
        mx.array(x_np), mx.array(r_np), mx.array(w_np), mx.array(signs_np), eps=eps, pack_b=0
    )
    h_pk, rot_pk, xs_pk = fused_add_rmsnorm_wht1024_signs(
        mx.array(x_np), mx.array(r_np), mx.array(w_np), mx.array(signs_np), eps=eps, pack_b=pack_b
    )
    raw = _make_random_tq1(128, d, seed=400 + n_tok)
    q_u4, d_f16 = repack_tq1_raw_to_t2b_u4(mx.array(raw), 128, d)
    y_unp = t2b_linear(rot_unp, xs_unp, q_u4, d_f16, out_dtype=mx.float32, x_is_packed=False)
    y_pk = t2b_linear(rot_pk, xs_pk, q_u4, d_f16, out_dtype=mx.float32, x_is_packed=(pack_b > 0))
    mx.eval(h_unp, h_pk, y_unp, y_pk)
    assert float(mx.max(mx.abs(h_unp - h_pk)).item()) == 0.0
    assert float(mx.max(mx.abs(y_unp - y_pk)).item()) == 0.0

    # 3. fused_swiglu_wht1024_signs, fused_attn_gate_wht1024_signs, fused_gdn_norm_gate_wht1024_signs
    gu_np = rng.standard_normal((1, n_tok, 2 * d)).astype(np.float32)
    sw_rot, _ = fused_swiglu_wht1024_signs(mx.array(gu_np), mx.array(signs_np))
    mx.eval(sw_rot)
    g, u = gu_np[..., :d], gu_np[..., d:]
    ref_sw = (_wht1024_cpu((g / (1.0 + np.exp(-g))) * u) * signs_np).astype(np.float16)
    assert float(np.max(np.abs(np.asarray(sw_rot).astype(np.float32) - ref_sw.astype(np.float32)))) < 5e-3

    ag_rot, _ = fused_attn_gate_wht1024_signs(mx.array(x_np), mx.array(r_np), mx.array(signs_np))
    mx.eval(ag_rot)
    ref_ag = (_wht1024_cpu(x_np * (1.0 / (1.0 + np.exp(-r_np)))) * signs_np).astype(np.float16)
    assert float(np.max(np.abs(np.asarray(ag_rot).astype(np.float32) - ref_ag.astype(np.float32)))) < 5e-3

    y_gdn = rng.standard_normal((1, n_tok, 16, 128)).astype(np.float32)
    z_gdn = rng.standard_normal((1, n_tok, 2048)).astype(np.float32)
    w_gdn = rng.uniform(0.5, 1.5, size=(128,)).astype(np.float32)
    gdn_rot, _ = fused_gdn_norm_gate_wht1024_signs(
        mx.array(y_gdn), mx.array(z_gdn), mx.array(w_gdn), mx.array(signs_np), eps=eps
    )
    mx.eval(gdn_rot)
    inv_g = 1.0 / np.sqrt(np.mean(y_gdn * y_gdn, axis=-1, keepdims=True) + eps)
    ref_gdn_in = (y_gdn * inv_g * w_gdn).reshape(1, n_tok, 2048) * (z_gdn / (1.0 + np.exp(-z_gdn)))
    ref_gdn = (_wht1024_cpu(ref_gdn_in) * signs_np).astype(np.float16)
    assert float(np.max(np.abs(np.asarray(gdn_rot).astype(np.float32) - ref_gdn.astype(np.float32)))) < 5e-3


# ==============================================================================
# 3. Q2_K Embedding & Q3_K LM Head (q4nib + q3k_soa32, Full + Small-B + Shortlist)
# ==============================================================================


def test_q2k_embedding_parity():
    vocab, k = 64, 512
    nb = k // 256
    rng = np.random.default_rng(7)
    raw = rng.integers(0, 256, size=(vocab, nb, 84), dtype=np.uint8)
    d = rng.uniform(0.01, 0.2, size=(vocab, nb)).astype(np.float16)
    dmin = rng.uniform(0.01, 0.2, size=(vocab, nb)).astype(np.float16)
    raw[:, :, 80:82] = np.frombuffer(d.tobytes(), dtype=np.uint8).reshape(vocab, nb, 2)
    raw[:, :, 82:84] = np.frombuffer(dmin.tobytes(), dtype=np.uint8).reshape(vocab, nb, 2)

    ref = _dequant_q2k_cpu(raw)
    ids = np.array([[0, 17, 63, 5]], dtype=np.int32)
    out = q2k_embed_gather(mx.array(raw), mx.array(ids), out_dtype=mx.float32)
    mx.eval(out)
    assert float(np.max(np.abs(np.asarray(out) - ref[ids]))) < 1e-5


@pytest.mark.parametrize("n_tok", [1, 2, 3, 4, 5, 6, 7, 8])
def test_q3k_lm_head_q4nib_and_soa32_smallb_and_shortlist_parity(n_tok: int):
    vocab, k = 256, 512
    nb = k // 256
    rng = np.random.default_rng(50 + n_tok)
    raw = rng.integers(0, 256, size=(vocab, nb, 110), dtype=np.uint8)
    d = rng.uniform(0.005, 0.05, size=(vocab, nb)).astype(np.float16)
    raw[:, :, 108:110] = np.frombuffer(d.tobytes(), dtype=np.uint8).reshape(vocab, nb, 2)
    raw_mx = mx.array(raw)

    hm_ref, qs_ref, sc_ref, d_ref = repack_q3k_aligned(raw_mx, vocab, k)
    q4, sc4, d4 = repack_q3k_to_q4nib_soa32(raw_mx, vocab, k)
    hm_s, qs_s, sc_s, d_s = repack_q3k_soa32(raw_mx, vocab, k)

    x_mx = mx.array(rng.standard_normal((1, n_tok, k)).astype(np.float16))
    y_ref = q3k_lm_head_gemv(x_mx, hm_ref, qs_ref, sc_ref, d_ref)
    y_q4 = q3k_q4nib_lm_head_gemv(x_mx, q4, sc4, d4)
    y_soa = q3k_soa32_lm_head_gemv(x_mx, hm_s, qs_s, sc_s, d_s)
    mx.eval(y_ref, y_q4, y_soa)

    rel_q4 = float(np.linalg.norm(np.asarray(y_q4) - np.asarray(y_ref)) / np.linalg.norm(np.asarray(y_ref)))
    rel_soa = float(np.linalg.norm(np.asarray(y_soa) - np.asarray(y_ref)) / np.linalg.norm(np.asarray(y_ref)))
    assert rel_q4 < 1e-3, f"q4nib rel_l2={rel_q4}"
    assert rel_soa < 1e-3, f"soa32 rel_l2={rel_soa}"

    # Exact 0.0 match between Small-B single-pass and B=1 per-token GEMV
    y_q4_b1 = mx.concatenate(
        [q3k_q4nib_lm_head_gemv(x_mx[:, i : i + 1, :], q4, sc4, d4) for i in range(n_tok)], axis=1
    )
    y_soa_b1 = mx.concatenate(
        [q3k_soa32_lm_head_gemv(x_mx[:, i : i + 1, :], hm_s, qs_s, sc_s, d_s) for i in range(n_tok)], axis=1
    )
    mx.eval(y_q4_b1, y_soa_b1)
    assert float(mx.max(mx.abs(y_q4 - y_q4_b1)).item()) == 0.0
    assert float(mx.max(mx.abs(y_soa - y_soa_b1)).item()) == 0.0

    # Shortlist parity with varying tile counts (verifies zero template M_TILES bug!)
    for tile_list in ([0, 3, 7], [0, 3, 7, 11, 15]):
        tids = mx.array(tile_list, dtype=mx.uint32)
        sl_q4 = q3k_q4nib_lm_head_gemv(x_mx, q4, sc4, d4, tile_ids=tids)
        sl_soa = q3k_soa32_lm_head_gemv(x_mx, hm_s, qs_s, sc_s, d_s, tile_ids=tids)
        mx.eval(sl_q4, sl_soa)
        rows = [t * 16 + r for t in tile_list for r in range(16)]
        assert float(mx.max(mx.abs(sl_q4 - y_q4[:, :, rows])).item()) == 0.0
        assert float(mx.max(mx.abs(sl_soa - y_soa[:, :, rows])).item()) == 0.0


# ==============================================================================
# 4. Detection Heuristic & Presence Penalty Semantics
# ==============================================================================


def test_is_loyal_gguf_source_detection(tmp_path):
    assert is_loyal_gguf_source("LoyalAI/loyal-6gb") is True
    assert is_loyal_gguf_source("/tmp/model/loyal-6gb.gguf") is True
    assert is_loyal_gguf_source("inductiveML/Coastline-Qwen4-35B-A3B-2.41bit") is False
    gguf_dir = tmp_path / "local_gguf"
    gguf_dir.mkdir()
    (gguf_dir / "custom.gguf").write_bytes(b"GGUF")
    assert is_loyal_gguf_source(gguf_dir) is True


def test_presence_penalty_semantics():
    logits = mx.array([5.0, 4.2, 3.0, 1.0], dtype=mx.float32)
    # Without penalty, token 0 wins
    t0 = int(sample_next_token(logits[None, :], temp=0.0, presence_penalty=0.0, seen_tokens={0}).item())
    assert t0 == 0
    # With presence_penalty=1.5 and token 0 seen, logit[0] becomes 3.5 < logit[1]=4.2 -> token 1 wins!
    t1 = int(sample_next_token(logits[None, :], temp=0.0, presence_penalty=1.5, seen_tokens={0}).item())
    assert t1 == 1
    # Direct helper preserves exact subtraction
    pen = _apply_presence_penalty(logits, {0, 2}, 1.5)
    mx.eval(pen)
    np.testing.assert_allclose(np.asarray(pen), np.array([3.5, 4.2, 1.5, 1.0], dtype=np.float32), atol=1e-6)


def test_server_accepts_presence_penalty():
    from coastline_mlx.server import ChatCompletionRequest, CompletionRequest

    req = ChatCompletionRequest(
        messages=[{"role": "user", "content": "hi"}],
        presence_penalty=1.5,
    )
    assert req.presence_penalty == 1.5
    creq = CompletionRequest(prompt="hi", presence_penalty=1.2)
    assert creq.presence_penalty == 1.2


def test_hot_session_pool_with_mtp_state_handle_exact_parity():
    """Verify HotSessionPool hot_live, checkpoint_rewind, and cancel recovery with MTPStateHandle."""
    from mlx_lm.models.cache import KVCache
    from coastline_mlx.model import CoastlineGDNCache
    from coastline_mlx.mtp import MTPStateHandle, speculative_stream_generate
    from coastline_mlx.qwen4.session import HotSessionPool

    class _DummyConfig:
        vocab_size = 64

    class _DummyLMHead:
        def __call__(self, h: mx.array, *, variant: str = "auto") -> mx.array:
            # Deterministic linear map [B, L, 16] -> [B, L, 64]
            b, l, d = h.shape
            w = mx.arange(64 * d, dtype=mx.float32).reshape(64, d) * 0.01
            return mx.matmul(h.astype(mx.float32), w.T)

    class _DummyTarget:
        config = _DummyConfig()

        def __init__(self) -> None:
            self.lm_head = _DummyLMHead()
            self.emb = mx.array(np.random.default_rng(7).standard_normal((64, 16)).astype(np.float32))

        def make_cache(self):
            return [CoastlineGDNCache(), KVCache()]

        def embed_tokens(self, ids: mx.array) -> mx.array:
            return self.emb[ids]

        def forward_hidden(self, ids: mx.array, cache=None, input_embeddings=None, *, variant="auto", capture_snapshots=False):
            x = input_embeddings if input_embeddings is not None else self.embed_tokens(ids)
            B, L, D = x.shape
            # Layer 0: simple running-sum recurrent GDN-like state + exact snapshots
            gdn_c, kv_c = cache[0], cache[1]
            prev = gdn_c[1] if gdn_c[1] is not None else mx.zeros((B, 1, D), dtype=mx.float32)
            outs = []
            snaps = []
            st = prev
            for t in range(L):
                st = 0.8 * st + x[:, t : t + 1, :]
                outs.append(st)
                if capture_snapshots and t < L - 1:
                    snaps.append(st)
            gdn_c[0] = mx.zeros((B, 3, D), dtype=mx.float32)
            gdn_c[1] = st
            if capture_snapshots:
                gdn_c.set_snapshots(mx.zeros((B, 3 + L, D), dtype=mx.float32), mx.stack(snaps, axis=0) if snaps else None, step_len=L, n_keep=3)
            h = mx.concatenate(outs, axis=1)
            # Layer 1: KVCache tracks exact offset
            kv_c.update_and_fetch(h.reshape(B, 1, L, D), h.reshape(B, 1, L, D))
            return h

        def __call__(self, ids: mx.array, cache=None, *, variant="auto", last_only=False, return_hidden=False, capture_snapshots=False):
            h = self.forward_hidden(ids, cache=cache, variant=variant, capture_snapshots=capture_snapshots)
            if last_only:
                h = h[:, -1:, :]
            lg = self.lm_head(h)
            return (lg, h) if return_hidden else lg

    class _DummyDrafter:
        def make_cache(self):
            return [KVCache()]

        def step_hidden(self, emb: mx.array, hidden: mx.array, cache):
            B, L, D = emb.shape
            h = 0.5 * emb + 0.5 * hidden
            cache[0].update_and_fetch(h.reshape(B, 1, L, D), h.reshape(B, 1, L, D))
            return h

        def prefill(self, target_model, prompt_ids_1d, target_hidden, cache):
            if int(prompt_ids_1d.shape[0]) > 1:
                self.step_hidden(target_model.embed_tokens(prompt_ids_1d[1:][None, :]), target_hidden[:, :-1, :], cache)

        def sync_accepted(self, target_model, accepted_draft_tokens, accepted_target_hiddens, cache):
            if accepted_draft_tokens:
                toks = mx.array(list(accepted_draft_tokens), dtype=mx.int32)[None, :]
                self.step_hidden(target_model.embed_tokens(toks), accepted_target_hiddens[:, : len(accepted_draft_tokens), :], cache)

        def draft(self, target_model, last_hidden, last_token, cache, *, num_draft_tokens=3, **kw):
            from coastline_mlx.mtp import DraftResult
            cur_h = last_hidden
            cur_tok = mx.array([[int(last_token)]], dtype=mx.int32)
            toks = []
            for _ in range(num_draft_tokens):
                cur_h = self.step_hidden(target_model.embed_tokens(cur_tok), cur_h, cache)
                lg = target_model.lm_head(cur_h)
                nt = int(mx.argmax(lg[0, 0], axis=-1).item())
                toks.append(nt)
                cur_tok = mx.array([[nt]], dtype=mx.int32)
            if len(toks) > 1:
                cache[0].trim(len(toks) - 1)
            return DraftResult(tokens=toks, actual_k=len(toks))

    target = _DummyTarget()
    drafter = _DummyDrafter()
    pool = HotSessionPool(max_slots=2, max_checkpoints=3)

    # Turn 1 (cold): prompt length 8, generate 5 tokens
    p1 = [1, 2, 3, 4, 5, 6, 7, 8]
    acq1 = pool.acquire(p1, make_cache_fn=target.make_cache, make_ring_fn=lambda: MTPStateHandle(drafter))
    assert acq1.match_mode == "cold" and acq1.prefix_len == 0
    st1 = {}
    gen1 = [
        s.token
        for s in speculative_stream_generate(
            target, drafter, p1, max_tokens=5, num_draft_tokens=2, temp=0.0,
            shortlist_size=0, cache=acq1.cache, mtp_state=acq1.ring, prefix_len=0, cache_state_out=st1,
        )
    ]
    ingested1 = p1 + st1["ingested_gen_tokens"]
    pool.commit(
        acq1, ingested1,
        post_prefill_snap=st1["post_prefill_snap"],
        post_prefill_ring_snap=st1["post_prefill_ring_snap"],
    )
    assert pool.stats()["cached_tokens_total"] == len(ingested1)

    # Turn 2 (hot_live extension of Turn 1): compare against completely cold Turn 2!
    p2 = ingested1 + [11, 12, 13]
    ref2 = [s.token for s in speculative_stream_generate(target, drafter, p2, max_tokens=6, num_draft_tokens=2, temp=0.0, shortlist_size=0)]
    acq2 = pool.acquire(p2, make_cache_fn=target.make_cache, make_ring_fn=lambda: MTPStateHandle(drafter))
    assert acq2.match_mode == "hot_live" and acq2.prefix_len == len(ingested1)
    assert acq2.ring.offset == len(ingested1) - 1
    st2 = {}
    warm2 = [
        s.token
        for s in speculative_stream_generate(
            target, drafter, p2, max_tokens=6, num_draft_tokens=2, temp=0.0,
            shortlist_size=0, cache=acq2.cache, mtp_state=acq2.ring, prefix_len=acq2.prefix_len, cache_state_out=st2,
        )
    ]
    assert warm2 == ref2
    pool.commit(
        acq2, p2 + st2["ingested_gen_tokens"],
        post_prefill_snap=st2["post_prefill_snap"],
        post_prefill_ring_snap=st2["post_prefill_ring_snap"],
    )

    # Turn 3 (checkpoint_rewind back to p1 post-prefill checkpoint len=8!): compare against cold!
    p3 = p1 + [21, 22, 23, 24]
    ref3 = [s.token for s in speculative_stream_generate(target, drafter, p3, max_tokens=5, num_draft_tokens=2, temp=0.0, shortlist_size=0)]
    acq3 = pool.acquire(p3, make_cache_fn=target.make_cache, make_ring_fn=lambda: MTPStateHandle(drafter))
    assert acq3.match_mode == "checkpoint_rewind" and acq3.prefix_len == len(p1)
    assert acq3.ring.offset == len(p1) - 1
    st3 = {}
    warm3 = [
        s.token
        for s in speculative_stream_generate(
            target, drafter, p3, max_tokens=5, num_draft_tokens=2, temp=0.0,
            shortlist_size=0, cache=acq3.cache, mtp_state=acq3.ring, prefix_len=acq3.prefix_len, cache_state_out=st3,
        )
    ]
    assert warm3 == ref3
    pool.commit(acq3, p3 + st3["ingested_gen_tokens"], cancelled=True)
    assert pool.stats()["cancels_rewound"] == 1


@pytest.mark.parametrize("step_len", [4, 8])
def test_gdn_zero_copy_replay_rollback_exact_parity(step_len: int):
    """Verify Zero-Copy GDN Replay Rollback matches `fused_gated_delta_with_snapshots` bit-for-bit."""
    from mlx_lm.models.gated_delta import gated_delta_kernel

    from coastline_mlx.kernels import fused_gated_delta_with_snapshots
    from coastline_mlx.model import CoastlineGDNCache

    mx.random.seed(900 + step_len)
    B, T, Hk, Hv, D = 1, step_len, 4, 8, 32
    q = (mx.random.normal((B, T, Hk, D)) * 0.2).astype(mx.bfloat16)
    k = (mx.random.normal((B, T, Hk, D)) * 0.2).astype(mx.bfloat16)
    v = (mx.random.normal((B, T, Hv, D)) * 0.2).astype(mx.bfloat16)
    g = (-mx.abs(mx.random.normal((B, T, Hv))) * 0.3).astype(mx.bfloat16)
    beta = mx.sigmoid(mx.random.normal((B, T, Hv))).astype(mx.bfloat16)
    init_state = (mx.random.normal((B, Hv, D, D)) * 0.1).astype(mx.float32)
    conv_hist = mx.random.normal((B, 3 + T, 64)).astype(mx.bfloat16)
    mx.eval(q, k, v, g, beta, init_state, conv_hist)

    y_ref, state_ref, snaps_ref = fused_gated_delta_with_snapshots(q, k, v, g, beta, state=init_state)
    y_zc, state_zc = gated_delta_kernel(q, k, v, g, beta, state=init_state, mask=None)
    mx.eval(y_ref, state_ref, snaps_ref, y_zc, state_zc)

    assert float(mx.max(mx.abs(y_zc.astype(mx.float32) - y_ref.astype(mx.float32))).item()) < 1e-3
    assert float(mx.max(mx.abs(state_zc - state_ref)).item()) < 1e-4

    for n_acc in range(T):
        c_ref = CoastlineGDNCache()
        c_ref[0] = conv_hist[:, -3:, :]
        c_ref[1] = state_ref
        c_ref.set_snapshots(conv_hist, snaps_ref, step_len=T, n_keep=3)
        c_ref.rollback(n_acc)

        c_zc = CoastlineGDNCache()
        c_zc[0] = conv_hist[:, -3:, :]
        c_zc[1] = state_zc
        c_zc.set_replay_snapshots(conv_hist, init_state, (q, k, v, g, beta), step_len=T, n_keep=3)
        c_zc.rollback(n_acc)

        mx.eval(c_ref[0], c_ref[1], c_zc[0], c_zc[1])
        assert float(mx.max(mx.abs(c_zc[0].astype(mx.float32) - c_ref[0].astype(mx.float32))).item()) == 0.0
        assert float(mx.max(mx.abs(c_zc[1] - c_ref[1])).item()) < 1e-4
        assert c_zc.replay_args is None and c_zc.pre_ssm is None
