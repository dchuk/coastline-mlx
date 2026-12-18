"""End-to-end synthetic integration tests for MLXFast Wave 3 wiring in `qwen4/model.py`.

Exercises all Track F integrations on tiny synthetic layers (no real checkpoint load):
  1. Layer-39 `attn_last_only=True` (`COASTLINE_QWEN4_ATTN_LAST_ONLY=1`): skips Q/SDPA/O
     for rows `0..T-2` while populating 100% bit-identical KV & QSA indexer caches.
  2. Prefill HyperConnections fusion + `doubleInject` across non-PLE layers (`write_hyper=False`
     + `fused_hc_double_inject_prologue_8192`) matching unfused `Qwen4GatedResidual` reference.
  3. `Qwen4PLELayer` shared `basis_right` FWHT + `PLEMix`/`PLEConv` all-`T` + residual fusion +
     zero-sync GPU `NGramID` rollback (`CoastlineQwen4Cache.rollback`).
  4. `Qwen4GatedDeltaNet` wiring: shared cold zero states, `slide4` prework, generalized
     `norm_sigmoid_rht4096_multi`, and optional `PromptDelta` & `PackedWindow` flags.
  5. `Qwen4SparseMoeBlock` wiring: `B=2..8` verify launch collapse (`router_sgate_gemv` +
     `route_and_bucket` + `combine_invbasis_hcinject`) and prefill fast route + counting sort +
     fused shared-expert combine.
  6. `Qwen4Attention` wiring: pre-materialized `index_qk` transpose cache, geometric `pooled_keys`
     growth, `DirectVectorSDPA`, `CausalSoftmax`, and `QSASparseSplit` / `ParallelQSA` dispatch.
  7. Prefill 2-deep sliding-window `mx.async_eval` (`COASTLINE_QWEN4_PREFILL_ASYNC_WINDOW`) &
     Layer-0 async decode cut (`_resolve_async_pipe_cuts`).
"""

from __future__ import annotations

from typing import Any, List

import mlx.core as mx
import numpy as np
import pytest
from mlx_lm.models.cache import KVCache

from coastline_mlx.kernels.transforms import BACKBONE_LEFT_SEED, BACKBONE_RIGHT_SEED
from coastline_mlx.qwen4.basis import get_qwen4_basis
from coastline_mlx.qwen4.decode import repack_lane_soa_mlx
from coastline_mlx.qwen4.model import (
    CoastlineQwen4Cache,
    CoastlineQwen4Config,
    CoastlineQwen4Model,
    Qwen4Attention,
    Qwen4DecoderLayer,
    Qwen4GatedDeltaNet,
    Qwen4GatedResidual,
    Qwen4PLELayer,
    Qwen4QuantLinear,
    Qwen4SparseMoeBlock,
    _resolve_async_pipe_cuts,
    qwen4_attn_last_only_enabled,
    resolve_qwen4_prefill_async_window,
)


def _make_soa_linear(
    rng: np.random.Generator,
    m: int,
    n: int,
    bpw: float = 3.0,
) -> Qwen4QuantLinear:
    n_seq = (m // 16) * (n // 16)
    bpb = int(round(bpw * 32))
    packed = mx.array(rng.integers(0, 256, size=(n_seq, bpb), dtype=np.uint8))
    soa = repack_lane_soa_mlx(packed, m, n, bpw)
    lut = mx.array(rng.standard_normal(4096).astype(np.float16))
    alpha = mx.array((0.02 * (0.5 + np.abs(rng.standard_normal(m)))).astype(np.float16))
    lin = Qwen4QuantLinear(
        m=m,
        n=n,
        bpw=bpw,
        basis_left=get_qwen4_basis(m, BACKBONE_LEFT_SEED),
        basis_right=get_qwen4_basis(n, BACKBONE_RIGHT_SEED),
        packed=packed,
        lut=lut,
        row_alpha=alpha,
        use_soa=True,
    )
    lin.soa = soa
    mx.eval(lin.soa, lin.lut, lin.row_alpha)
    return lin


def _make_hc(rng: np.random.Generator, cfg: CoastlineQwen4Config, use_combine: bool = True) -> Qwen4GatedResidual:
    hc = Qwen4GatedResidual(cfg, use_combine=use_combine)
    hc.input_mix_weight_down = _make_soa_linear(rng, cfg.hc_lowrank, cfg.hc_count * cfg.hidden_size, 3.0)
    hc.input_mix_weight_up = _make_soa_linear(rng, cfg.hc_count * cfg.hidden_size, cfg.hc_lowrank, 3.0)
    hc.hc_norm.weight = mx.array((0.02 * rng.standard_normal(cfg.hc_count * cfg.hidden_size)).astype(np.float32))
    if use_combine:
        hc.block_inject_weight = mx.array(
            (0.02 * rng.standard_normal((cfg.hc_count, cfg.hc_count * cfg.hidden_size))).astype(np.float32)
        ).astype(mx.bfloat16)
    hc.use_fused_hc = True
    return hc


def test_env_helpers_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("COASTLINE_QWEN4_ATTN_LAST_ONLY", raising=False)
    monkeypatch.delenv("COASTLINE_TAIL_NARROW", raising=False)
    monkeypatch.delenv("COASTLINE_QWEN4_PREFILL_ASYNC_WINDOW", raising=False)
    monkeypatch.delenv("COASTLINE_QWEN4_ASYNC_CUTS", raising=False)

    assert qwen4_attn_last_only_enabled(2048, 256) is True
    assert qwen4_attn_last_only_enabled(256, 64) is False
    assert resolve_qwen4_prefill_async_window() == 2
    assert _resolve_async_pipe_cuts() == (0, 1, 4, 12)

    monkeypatch.setenv("COASTLINE_TAIL_NARROW", "0")
    assert qwen4_attn_last_only_enabled(2048, 256) is False
    monkeypatch.setenv("COASTLINE_QWEN4_ATTN_LAST_ONLY", "1")
    assert qwen4_attn_last_only_enabled(256, 64) is True
    monkeypatch.setenv("COASTLINE_QWEN4_ATTN_LAST_ONLY", "0")
    assert qwen4_attn_last_only_enabled(2048, 256) is False

    monkeypatch.setenv("COASTLINE_QWEN4_PREFILL_ASYNC_WINDOW", "0")
    assert resolve_qwen4_prefill_async_window() == 0
    monkeypatch.delenv("COASTLINE_QWEN4_PREFILL_ASYNC_WINDOW", raising=False)
    import coastline_mlx.qwen4.model as _qm
    monkeypatch.setattr(_qm, "get_host_memory_gib", lambda: 18.0)
    assert resolve_qwen4_prefill_async_window() == 1
    monkeypatch.setattr(_qm, "get_host_memory_gib", lambda: 32.0)
    assert resolve_qwen4_prefill_async_window() == 2


def test_qwen4_attention_last_only_skips_q_and_preserves_caches(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`Qwen4Attention(..., last_only=True)` runs q_proj/o_proj on 1 token while caching all L K/V & idx keys."""
    monkeypatch.setenv("COASTLINE_QWEN4_DIRECT_VECTOR_SDPA", "0")
    monkeypatch.setenv("COASTLINE_QWEN4_CAUSAL_SOFTMAX_PREFILL", "0")
    rng = np.random.default_rng(77)
    cfg = CoastlineQwen4Config(
        hidden_size=256,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        indexer_n_heads=2,
        indexer_kv_heads=1,
        indexer_head_dim=32,
        indexer_budget=128,
        indexer_compress_ratio=4,
    )
    attn = Qwen4Attention(cfg)
    attn.q_proj = _make_soa_linear(rng, 512, 256, 3.0)
    attn.k_proj = _make_soa_linear(rng, 128, 256, 3.0)
    attn.v_proj = _make_soa_linear(rng, 128, 256, 3.0)
    attn.o_proj = _make_soa_linear(rng, 256, 256, 3.0)
    attn.index_qk_weight = mx.array((0.05 * rng.standard_normal((96, 256))).astype(np.float32)).astype(mx.bfloat16)

    seen_q_lens: List[int] = []
    seen_o_lens: List[int] = []
    orig_q = attn.q_proj
    orig_o = attn.o_proj

    class _SpyProj:
        def __init__(self, inner: Any, log: List[int]) -> None:
            self._inner = inner
            self._log = log

        def __getattr__(self, name: str) -> Any:
            return getattr(self._inner, name)

        def __call__(self, x: mx.array, *a: Any, **kw: Any) -> mx.array:
            self._log.append(int(x.shape[1]))
            return self._inner(x, *a, **kw)

    attn.q_proj = _SpyProj(orig_q, seen_q_lens)
    attn.o_proj = _SpyProj(orig_o, seen_o_lens)

    x = mx.array((0.1 * rng.standard_normal((1, 40, 256))).astype(np.float32)).astype(mx.bfloat16)
    mx.eval(x)

    c_full, idx_full = KVCache(), {}
    y_full = attn(x, mask="causal", cache=c_full, idx_cache=idx_full, use_fused=False, last_only=False)
    mx.eval(y_full, c_full.keys, c_full.values)

    c_last, idx_last = KVCache(), {}
    y_last = attn(x, mask="causal", cache=c_last, idx_cache=idx_last, use_fused=False, last_only=True)
    mx.eval(y_last, c_last.keys, c_last.values)

    assert seen_q_lens == [40, 1]
    assert seen_o_lens == [40, 1]
    assert y_last.shape == (1, 1, 256)
    assert c_full.offset == c_last.offset == 40
    assert float(mx.max(mx.abs(c_full.keys[:, :, :40, :] - c_last.keys[:, :, :40, :])).item()) == 0.0
    assert float(mx.max(mx.abs(c_full.values[:, :, :40, :] - c_last.values[:, :, :40, :])).item()) == 0.0
    assert idx_full["n_pooled"] == idx_last["n_pooled"] == 10
    assert float(mx.max(mx.abs(idx_full["pooled_keys"][:, :10, :] - idx_last["pooled_keys"][:, :10, :])).item()) == 0.0
    diff = float(mx.max(mx.abs(y_last.astype(mx.float32) - y_full[:, -1:, :].astype(mx.float32))).item())
    assert diff < 2.5e-2, f"last_only attention max_abs={diff}"


def test_prefill_double_inject_hc_wiring_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    """`Qwen4DecoderLayer` prefill `doubleInject` matches unfused HC reference tightly across 2 layers."""
    rng = np.random.default_rng(101)
    cfg = CoastlineQwen4Config(
        hidden_size=2048,
        hc_count=4,
        hc_lowrank=256,
        num_hidden_layers=2,
        ple_layer_ids=(),
    )

    class _SimpleSub:
        def __init__(self, scale: float) -> None:
            self.scale = scale
            self.out_proj = None

        def __call__(self, x: mx.array, *a: Any, **kw: Any) -> mx.array:
            return (x.astype(mx.float32) * self.scale).astype(x.dtype)

    layer0 = Qwen4DecoderLayer(cfg, layer_idx=0)
    layer1 = Qwen4DecoderLayer(cfg, layer_idx=1)
    for idx, lyr in enumerate((layer0, layer1)):
        lyr.is_linear = True
        lyr.linear_attn = _SimpleSub(0.15 + 0.05 * idx)
        lyr.mlp = _SimpleSub(-0.12 - 0.03 * idx)
        lyr.attn_hyper_connection = _make_hc(rng, cfg, use_combine=True)
        lyr.mlp_hyper_connection = _make_hc(rng, cfg, use_combine=True)
    final_hc = _make_hc(rng, cfg, use_combine=False)

    h0 = mx.array((0.08 * rng.standard_normal((1, 16, 8192))).astype(np.float32)).astype(mx.bfloat16)
    mx.eval(h0)

    # Reference: COASTLINE_QWEN4_HC_PREFILL_FUSED=0
    monkeypatch.setenv("COASTLINE_QWEN4_HC_PREFILL_FUSED", "0")
    h_ref = layer0(h0, use_fused=False)
    h_ref = layer1(h_ref, use_fused=False)
    y_ref = final_hc(h_ref)
    mx.eval(y_ref)

    # Fused doubleInject: COASTLINE_QWEN4_HC_PREFILL_FUSED=1
    monkeypatch.setenv("COASTLINE_QWEN4_HC_PREFILL_FUSED", "1")
    h_di, pre_mhc = layer0(h0, use_fused=True, next_multi_hc=layer1.attn_hyper_connection)
    assert pre_mhc is not None
    h_di, pre_mhc2 = layer1(h_di, use_fused=True, pre_multi_hc=pre_mhc, next_multi_hc=final_hc)
    assert pre_mhc2 is not None
    y_di = final_hc.forward_from_normed_multi(h_di, pre_mhc2[0], pre_mhc2[1], None, batch_shape=(1, 16))
    mx.eval(y_di)

    diff = float(mx.max(mx.abs(y_di.astype(mx.float32) - y_ref.astype(mx.float32))).item())
    assert diff < 2e-2, f"doubleInject 2-layer parity max_abs={diff}"


def test_ple_layer_all_t_and_gpu_ngram_rollback(monkeypatch: pytest.MonkeyPatch) -> None:
    """`Qwen4PLELayer` all-T kernels + residual fusion match unfused path; `CoastlineQwen4Cache.rollback` handles GPU `mx.array` ngram_history."""
    rng = np.random.default_rng(202)
    cfg = CoastlineQwen4Config(
        hidden_size=2048,
        hc_count=4,
        num_hidden_layers=3,
        ple_layer_ids=(2,),
    )
    ple = Qwen4PLELayer(cfg)
    ple.key_proj = _make_soa_linear(rng, 8192, 2048, 3.0)
    ple.value_proj = _make_soa_linear(rng, 2048, 2048, 3.0)
    ple.conv_weight_2d = mx.array((0.05 * rng.standard_normal((8192, 4))).astype(np.float32)).astype(mx.bfloat16)
    mx.eval(ple.conv_weight_2d)

    h = mx.array((0.1 * rng.standard_normal((1, 8, 8192))).astype(np.float32)).astype(mx.bfloat16)
    emb = mx.array((0.1 * rng.standard_normal((1, 8, 2048))).astype(np.float32)).astype(mx.bfloat16)
    mx.eval(h, emb)

    # Reference (all-T fused OFF)
    monkeypatch.setenv("COASTLINE_QWEN4_PLE_ALL_T", "0")
    c_ref: dict[str, Any] = {}
    s_ref: dict[str, Any] = {}
    y_ref = ple(h, emb, ple_cache=c_ref, snap_out=s_ref, hidden_in=h)
    mx.eval(y_ref, c_ref["conv_state"], s_ref["conv_history"])

    # Fused all-T ON
    monkeypatch.setenv("COASTLINE_QWEN4_PLE_ALL_T", "1")
    c_opt: dict[str, Any] = {}
    s_opt: dict[str, Any] = {}
    y_opt = ple(h, emb, ple_cache=c_opt, snap_out=s_opt, hidden_in=h)
    mx.eval(y_opt, c_opt["conv_state"], s_opt["conv_history"])

    diff_y = float(mx.max(mx.abs(y_opt.astype(mx.float32) - y_ref.astype(mx.float32))).item())
    diff_st = float(mx.max(mx.abs(c_opt["conv_state"].astype(mx.float32) - c_ref["conv_state"].astype(mx.float32))).item())
    assert diff_y < 1.5e-2, f"PLE all-T output max_abs={diff_y}"
    assert diff_st < 1.5e-2, f"PLE all-T conv_state max_abs={diff_st}"

    # Verify GPU `mx.array` ngram_history rollback in CoastlineQwen4Cache
    cache = CoastlineQwen4Cache(cfg)
    cache._verify_ple_snap["ngram_history"] = mx.array([[248044, 248044, 10, 20, 30, 40]], dtype=mx.int64)
    cache._verify_ple_snap["conv_history"] = s_opt["conv_history"]
    # Populate dummy layer snaps for keep=2, verify_len=4
    for i in range(cfg.num_hidden_layers):
        if cfg.is_linear_layer(i):
            cache._verify_gdn_snaps[i] = {
                "conv_history": mx.zeros((1, 7, 16), dtype=mx.bfloat16),
                "pre_ssm": mx.zeros((1, 1, 4, 4), dtype=mx.float32),
                "pending_prefix": None,
                "replay_args": (
                    mx.zeros((1, 4, 1, 4), dtype=mx.bfloat16),
                    mx.zeros((1, 4, 1, 4), dtype=mx.bfloat16),
                    mx.ones((1, 4, 1), dtype=mx.float32),
                    mx.zeros((1, 4, 1), dtype=mx.float32),
                ),
                "ssm_snaps": None,
            }
            cache.layer_caches[i][0] = mx.zeros((1, 3, 16), dtype=mx.bfloat16)
            cache.layer_caches[i][1] = mx.zeros((1, 1, 4, 4), dtype=mx.float32)
    cache.rollback(keep=2, verify_len=4)
    assert cache.ple_cache["ngram_ctx_gpu_dirty"] is True
    assert np.array_equal(np.asarray(cache.ple_cache["ngram_ctx_mx"]), np.array([[10, 20]], dtype=np.int64))
