"""Unit tests for Qwen4-35B-A3B, Loyal-6GB, and Qwen3.8-27B long-prefill optimizations."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, List
from unittest import mock

import mlx.core as mx
import numpy as np
import pytest

from coastline_mlx.kernels.transforms import BACKBONE_LEFT_SEED, BACKBONE_RIGHT_SEED
from coastline_mlx.loyal import model as loyal_model_mod
from coastline_mlx.loyal.model import LoyalQwen38Model
from coastline_mlx.model import CoastlineQwen38Config
from coastline_mlx import mtp as mtp_mod
from coastline_mlx.mtp import (
    _maybe_clear_prefill_cache,
    _resolve_prefill_step_size,
    speculative_stream_generate,
    stream_generate_tokens,
)
from coastline_mlx.qwen4 import dflash as dflash_mod
from coastline_mlx.qwen4 import model as qwen4_model_mod
from coastline_mlx.qwen4.basis import get_qwen4_basis
from coastline_mlx.qwen4.decode import repack_lane_soa_mlx
from coastline_mlx.qwen4.dflash import (
    _resolve_qwen4_prefill_step_size,
    speculative_stream_generate_qwen4_dflash,
)
from coastline_mlx.qwen4.model import (
    CoastlineQwen4Config,
    CoastlineQwen4Model,
    Qwen4QuantLinear,
    Qwen4SparseMoeBlock,
    _qwen4_gpu_moe_prefill_enabled,
)


# ==============================================================================
# Helpers
# ==============================================================================


def _make_qwen4_shared_linear(
    rng: np.random.Generator,
    m: int,
    n: int,
    bpw: float = 3.0,
) -> Qwen4QuantLinear:
    n_seq = (m // 16) * (n // 16)
    bpb = int(round(bpw * 32))
    packed = mx.array(rng.integers(0, 256, size=(n_seq, bpb), dtype=np.uint8))
    row_alpha = mx.array((0.02 * (0.5 + np.abs(rng.standard_normal(m)))).astype(np.float16))
    lut = mx.array(rng.standard_normal(4096).astype(np.float16))
    return Qwen4QuantLinear(
        m=m,
        n=n,
        bpw=bpw,
        packed=packed,
        row_alpha=row_alpha,
        lut=lut,
        basis_left=get_qwen4_basis(m, BACKBONE_LEFT_SEED),
        basis_right=get_qwen4_basis(n, BACKBONE_RIGHT_SEED),
        use_soa=True,
    )


def _build_synthetic_qwen4_moe(
    *,
    seed: int = 2026,
    hidden_size: int = 512,
    num_experts: int = 256,
    top_k: int = 8,
    suppress_first_n_experts: int = 0,
) -> Qwen4SparseMoeBlock:
    """Build a synthetic 256-expert SoA `Qwen4SparseMoeBlock` with realistic Qwen4 scales."""
    rng = np.random.default_rng(seed)
    inter_size = 512
    num_clusters = 8
    cfg = CoastlineQwen4Config(
        num_hidden_layers=1,
        hidden_size=hidden_size,
        num_experts=num_experts,
        num_experts_per_tok=top_k,
        moe_intermediate_size=inter_size,
        shared_expert_intermediate_size=inter_size,
        norm_topk_prob=True,
    )
    moe = Qwen4SparseMoeBlock(cfg)

    router_np = (0.05 * rng.standard_normal((num_experts, hidden_size))).astype(np.float32)
    if suppress_first_n_experts > 0:
        # Channel 0 of test input is set to +1.0 -> strongly negative logit forces 0 tokens to these experts.
        router_np[:suppress_first_n_experts, 0] = -100.0
    moe.router_weight = mx.array(router_np).astype(mx.bfloat16)
    moe.shared_gate_weight = mx.array(
        (0.05 * rng.standard_normal((1, hidden_size))).astype(np.float32)
    ).astype(mx.bfloat16)

    moe.shared_gate = _make_qwen4_shared_linear(rng, inter_size, hidden_size, bpw=3.0)
    moe.shared_up = _make_qwen4_shared_linear(rng, inter_size, hidden_size, bpw=3.0)
    moe.shared_down = _make_qwen4_shared_linear(rng, hidden_size, inter_size, bpw=3.0)

    def _make_moe_weights(m: int, n: int, bpw: float):
        n_seq = (m // 16) * (n // 16)
        bpb = int(round(bpw * 32))
        pk = mx.array(rng.integers(0, 256, size=(num_experts, n_seq, bpb), dtype=np.uint8))
        soa = repack_lane_soa_mlx(pk, m, n, bpw)
        luts = mx.array(rng.standard_normal((num_clusters, 4096)).astype(np.float16))
        alpha = mx.array(
            (0.02 * (0.5 + np.abs(rng.standard_normal((num_experts, m))))).astype(np.float16)
        )
        cid = mx.array(rng.integers(0, num_clusters, size=(num_experts,), dtype=np.uint8))
        return soa, luts, alpha, cid

    moe.gate_soa, moe.gate_luts, moe.gate_alpha, moe.gate_cid = _make_moe_weights(
        inter_size, hidden_size, 2.0
    )
    moe.up_soa, moe.up_luts, moe.up_alpha, moe.up_cid = _make_moe_weights(
        inter_size, hidden_size, 2.0
    )
    moe.down_soa, moe.down_luts, moe.down_alpha, moe.down_cid = _make_moe_weights(
        hidden_size, inter_size, 3.0
    )
    # Keep CPU-sorted reference on exact chunk_c=32 gather_mm path for clean A/B comparison.
    moe.use_prefill_moe_hybrid = False
    mx.eval(
        moe.router_weight,
        moe.shared_gate_weight,
        moe.gate_soa,
        moe.gate_luts,
        moe.gate_alpha,
        moe.gate_cid,
        moe.up_soa,
        moe.up_luts,
        moe.up_alpha,
        moe.up_cid,
        moe.down_soa,
        moe.down_luts,
        moe.down_alpha,
        moe.down_cid,
        moe._all_experts,
        moe.shared_gate.soa,
        moe.shared_up.soa,
        moe.shared_down.soa,
    )
    return moe


# ==============================================================================
# 1. Qwen4 Zero-Sync GPU MoE Long Prefill Parity & Env Toggle Tests
# ==============================================================================


@pytest.mark.parametrize("use_fp16", [False, True])
def test_qwen4_gpu_moe_prefill_parity_n512(
    monkeypatch: pytest.MonkeyPatch,
    use_fp16: bool,
) -> None:
    """Zero-sync GPU MoE at N_tok=512 matches CPU-sorted chunk_c=32 reference tightly."""
    moe = _build_synthetic_qwen4_moe(seed=2026 + int(use_fp16), hidden_size=512, num_experts=256)
    moe.use_prefill_moe_fp16 = use_fp16

    rng = np.random.default_rng(777 + int(use_fp16))
    x = mx.array(rng.standard_normal((1, 512, 512)).astype(np.float32)).astype(mx.bfloat16)
    mx.eval(x)

    monkeypatch.setenv("COASTLINE_QWEN4_FUSED_MOE_MMA", "0")
    monkeypatch.setenv("COASTLINE_QWEN4_GPU_MOE_PREFILL", "0")
    y_ref = moe(x)
    mx.eval(y_ref)

    monkeypatch.setenv("COASTLINE_QWEN4_GPU_MOE_PREFILL", "1")
    moe._low_mem_prefill = False
    y_gpu_hi = moe(x)
    mx.eval(y_gpu_hi)

    moe._low_mem_prefill = True
    y_gpu_lo = moe(x)
    mx.eval(y_gpu_lo)

    assert y_gpu_hi.shape == (1, 512, 512)
    assert y_gpu_hi.dtype == mx.bfloat16
    assert y_gpu_lo.shape == (1, 512, 512)
    assert y_gpu_lo.dtype == mx.bfloat16

    ref_np = np.asarray(y_ref.astype(mx.float32))
    hi_np = np.asarray(y_gpu_hi.astype(mx.float32))
    lo_np = np.asarray(y_gpu_lo.astype(mx.float32))

    # `_low_mem_prefill` only adds intermediate mx.eval barriers -> must be bit-identical.
    assert np.array_equal(hi_np, lo_np), "low_mem_prefill=True vs False must be bit-identical"

    rel_l2 = float(np.linalg.norm(hi_np - ref_np) / max(np.linalg.norm(ref_np), 1e-9))
    max_abs = float(np.max(np.abs(hi_np - ref_np)))
    assert rel_l2 < 1e-3, f"use_fp16={use_fp16}: rel_l2={rel_l2:.6e} >= 1e-3"
    assert max_abs < 5e-3, f"use_fp16={use_fp16}: max_abs={max_abs:.6e} >= 5e-3"


def test_qwen4_gpu_moe_prefill_parity_with_inactive_experts(monkeypatch: pytest.MonkeyPatch) -> None:
    """Zero-sync GPU MoE handles non-contiguous sorted expert IDs (many 0-token experts)."""
    moe = _build_synthetic_qwen4_moe(
        seed=4096,
        hidden_size=512,
        num_experts=256,
        suppress_first_n_experts=64,
    )
    moe.use_prefill_moe_fp16 = True

    rng = np.random.default_rng(4097)
    x_np = rng.standard_normal((1, 512, 512)).astype(np.float32)
    x_np[:, :, 0] = 1.0
    x = mx.array(x_np).astype(mx.bfloat16)
    mx.eval(x)

    monkeypatch.setenv("COASTLINE_QWEN4_FUSED_MOE_MMA", "0")
    monkeypatch.setenv("COASTLINE_QWEN4_GPU_MOE_PREFILL", "0")
    y_ref = moe(x)
    monkeypatch.setenv("COASTLINE_QWEN4_GPU_MOE_PREFILL", "1")
    moe._low_mem_prefill = False
    y_gpu = moe(x)
    mx.eval(y_ref, y_gpu)

    ref_np = np.asarray(y_ref.astype(mx.float32))
    gpu_np = np.asarray(y_gpu.astype(mx.float32))
    rel_l2 = float(np.linalg.norm(gpu_np - ref_np) / max(np.linalg.norm(ref_np), 1e-9))
    max_abs = float(np.max(np.abs(gpu_np - ref_np)))
    assert rel_l2 < 1e-3, f"sparse experts rel_l2={rel_l2:.6e} >= 1e-3"
    assert max_abs < 5e-3, f"sparse experts max_abs={max_abs:.6e} >= 5e-3"


def test_qwen4_gpu_moe_prefill_env_toggle(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("COASTLINE_QWEN4_GPU_MOE_PREFILL", raising=False)
    assert _qwen4_gpu_moe_prefill_enabled() is True

    for val in ("", "auto", "1", "true", "YES", "on"):
        monkeypatch.setenv("COASTLINE_QWEN4_GPU_MOE_PREFILL", val)
        assert _qwen4_gpu_moe_prefill_enabled() is True

    for val in ("0", "false", "NO", "off"):
        monkeypatch.setenv("COASTLINE_QWEN4_GPU_MOE_PREFILL", val)
        assert _qwen4_gpu_moe_prefill_enabled() is False

    monkeypatch.setenv("COASTLINE_QWEN4_GPU_MOE_PREFILL", "invalid_value")
    with pytest.raises(ValueError, match="COASTLINE_QWEN4_GPU_MOE_PREFILL"):
        _qwen4_gpu_moe_prefill_enabled()


def test_qwen4_forward_hidden_per_layer_eval(monkeypatch: pytest.MonkeyPatch) -> None:
    """`CoastlineQwen4Model.forward_hidden` evals after every layer when `B*T >= 512` & GPU MoE is on."""
    cfg = CoastlineQwen4Config(
        num_hidden_layers=3,
        hidden_size=512,
        hc_count=4,
        hc_lowrank=256,
        num_experts=16,
        moe_intermediate_size=512,
        shared_expert_intermediate_size=512,
        ple_layer_ids=(),
    )
    model = CoastlineQwen4Model(cfg, engram_table=None)
    model.embed_tokens = lambda ids: mx.zeros((int(ids.shape[0]), int(ids.shape[1]), 512), dtype=mx.bfloat16)

    class _DummyLayer:
        ple = None
        is_linear = True

        def supports_hc_fuse_decode(self, _use_fused: bool) -> bool:
            return False

        def __call__(self, h: mx.array, **_kwargs: Any) -> mx.array:
            return h + mx.array(0.0, dtype=h.dtype)

    model.layers = [_DummyLayer(), _DummyLayer(), _DummyLayer()]
    model.hyper_connection_mixer = lambda h: h[:, :, :512]
    cache = model.make_cache()

    eval_calls = 0
    async_eval_calls = 0
    real_eval = mx.eval
    real_async_eval = mx.async_eval

    def _counting_eval(*args: Any, **kwargs: Any):
        nonlocal eval_calls
        eval_calls += 1
        return real_eval(*args, **kwargs)

    def _counting_async_eval(*args: Any, **kwargs: Any):
        nonlocal async_eval_calls
        async_eval_calls += 1
        return real_async_eval(*args, **kwargs)

    ids_512 = mx.zeros((1, 512), dtype=mx.int32)
    ids_64 = mx.zeros((1, 64), dtype=mx.int32)

    with (
        mock.patch.object(qwen4_model_mod.mx, "eval", side_effect=_counting_eval),
        mock.patch.object(qwen4_model_mod.mx, "async_eval", side_effect=_counting_async_eval),
    ):
        monkeypatch.setenv("COASTLINE_QWEN4_GPU_MOE_PREFILL", "1")
        # Default Wave 3 sliding-window async eval (window=2): 3 async_evals + 1 bounded sync drain
        monkeypatch.delenv("COASTLINE_QWEN4_PREFILL_ASYNC_WINDOW", raising=False)
        eval_calls = 0
        async_eval_calls = 0
        out = model.forward_hidden(ids_512, cache=cache)
        assert async_eval_calls == 3, f"Expected 3 per-layer async_evals at T=512, got {async_eval_calls}"
        assert eval_calls == 1, f"Expected 1 bounded sync eval at T=512 (window=2, 3 layers), got {eval_calls}"
        assert out.shape == (1, 512, 512)

        # Explicit sync per-layer fallback (window=0): 3 sync evals, 0 async_evals
        monkeypatch.setenv("COASTLINE_QWEN4_PREFILL_ASYNC_WINDOW", "0")
        eval_calls = 0
        async_eval_calls = 0
        out = model.forward_hidden(ids_512, cache=cache)
        assert eval_calls == 3, f"Expected 3 per-layer evals at T=512 (window=0), got {eval_calls}"
        assert async_eval_calls == 0
        assert out.shape == (1, 512, 512)

        eval_calls = 0
        async_eval_calls = 0
        _ = model.forward_hidden(ids_64, cache=None)
        assert eval_calls == 0 and async_eval_calls == 0, f"Expected 0 per-layer evals at T=64, got {eval_calls}/{async_eval_calls}"

        monkeypatch.setenv("COASTLINE_QWEN4_GPU_MOE_PREFILL", "0")
        eval_calls = 0
        async_eval_calls = 0
        _ = model.forward_hidden(ids_512, cache=None)
        assert eval_calls == 0 and async_eval_calls == 0, f"Expected 0 per-layer evals when disabled, got {eval_calls}/{async_eval_calls}"


# ==============================================================================
# 2. Qwen4 Adaptive Prefill Step Size & DFlash2 Chunking Tests
# ==============================================================================


def test_qwen4_low_mem_and_dflash_adaptive_prefill_step_size(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = CoastlineQwen4Config(
        num_hidden_layers=1,
        hidden_size=512,
        num_experts=256,
        moe_intermediate_size=512,
    )
    with mock.patch.object(qwen4_model_mod, "get_host_memory_gib", return_value=32.0):
        moe_hi = Qwen4SparseMoeBlock(cfg)
        assert moe_hi._low_mem_prefill is False
        assert moe_hi._all_experts.dtype == mx.uint16
        assert moe_hi._all_experts.shape == (256,)

    with mock.patch.object(qwen4_model_mod, "get_host_memory_gib", return_value=18.0):
        moe_lo = Qwen4SparseMoeBlock(cfg)
        assert moe_lo._low_mem_prefill is True

    monkeypatch.delenv("COASTLINE_QWEN4_GPU_MOE_PREFILL", raising=False)
    with mock.patch.object(qwen4_model_mod, "get_host_memory_gib", return_value=32.0):
        assert _resolve_qwen4_prefill_step_size(None) == (1024, False)
        assert _resolve_qwen4_prefill_step_size(256) == (256, False)

    with mock.patch.object(qwen4_model_mod, "get_host_memory_gib", return_value=20.0):
        # 20 GiB RAM -> ~13.4 GiB Metal working set (< 20 GiB compact threshold -> 256 micro-step + low_mem)
        assert _resolve_qwen4_prefill_step_size(None) == (256, True)

    with mock.patch.object(qwen4_model_mod, "get_host_memory_gib", return_value=18.0):
        assert _resolve_qwen4_prefill_step_size(None) == (256, True)

    monkeypatch.setenv("COASTLINE_QWEN4_GPU_MOE_PREFILL", "0")
    with mock.patch.object(qwen4_model_mod, "get_host_memory_gib", return_value=32.0):
        assert _resolve_qwen4_prefill_step_size(None) == (512, False)


def test_dflash_speculative_stream_chunk_sizes(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify actual chunk lengths passed to `model.forward_hidden` in `speculative_stream_generate_qwen4_dflash`."""

    class _DummyCache:
        offset = 0

        def materialize(self) -> None:
            pass

    class _DummyRing:
        seq_pos = 0
        ctx_len = 0
        max_ctx_tokens = 64

        def advance_skipped_prefix(self, n: int) -> None:
            self.seq_pos += int(n)

        def materialize(self) -> None:
            pass

        def snapshot(self) -> Any:
            return None

    class _RecordingTarget:
        def __init__(self) -> None:
            self.chunk_lens: List[int] = []

        def make_cache(self) -> _DummyCache:
            return _DummyCache()

        def forward_hidden(
            self,
            input_ids: mx.array,
            cache: Any = None,
            *,
            tap_layers: Any = None,
            tap_mode: str = "post_next_hc_mix",
            capture_snapshots: bool = False,
        ) -> Any:
            del cache, tap_mode, capture_snapshots
            seq_len = int(input_ids.shape[1])
            self.chunk_lens.append(seq_len)
            h = mx.zeros((1, seq_len, 16), dtype=mx.float32)
            if tap_layers:
                return h, mx.zeros((1, seq_len, 16), dtype=mx.float32)
            return h

        def lm_head(self, hidden: mx.array) -> mx.array:
            return mx.zeros((1, int(hidden.shape[1]), 32), dtype=mx.float32)

    class _DummyDrafter:
        tap_mode = "post_next_hc_mix"
        config = SimpleNamespace(target_layer_ids=(0,), num_proposals=4)

        def make_ring(self) -> _DummyRing:
            return _DummyRing()

        def append_context_hidden(self, taps: mx.array, ring: _DummyRing, lazy: bool = False) -> None:
            del lazy
            ring.seq_pos += int(taps.shape[1])
            ring.ctx_len = min(ring.max_ctx_tokens, ring.ctx_len + int(taps.shape[1]))

    prompt = list(range(1500))

    monkeypatch.setenv("COASTLINE_QWEN4_GPU_MOE_PREFILL", "1")
    with mock.patch.object(qwen4_model_mod, "get_host_memory_gib", return_value=32.0):
        tgt_hi = _RecordingTarget()
        steps = list(
            speculative_stream_generate_qwen4_dflash(
                tgt_hi, _DummyDrafter(), prompt, max_tokens=1, temp=0.0
            )
        )
        assert len(steps) == 1
        assert tgt_hi.chunk_lens == [1024, 476]

    with mock.patch.object(qwen4_model_mod, "get_host_memory_gib", return_value=16.0):
        tgt_lo = _RecordingTarget()
        steps = list(
            speculative_stream_generate_qwen4_dflash(
                tgt_lo, _DummyDrafter(), prompt, max_tokens=1, temp=0.0
            )
        )
        assert len(steps) == 1
        assert tgt_lo.chunk_lens == [256, 256, 256, 256, 256, 220]

    monkeypatch.setenv("COASTLINE_QWEN4_GPU_MOE_PREFILL", "0")
    with mock.patch.object(qwen4_model_mod, "get_host_memory_gib", return_value=32.0):
        tgt_off = _RecordingTarget()
        steps = list(
            speculative_stream_generate_qwen4_dflash(
                tgt_off, _DummyDrafter(), prompt, max_tokens=1, temp=0.0
            )
        )
        assert len(steps) == 1
        assert tgt_off.chunk_lens == [512, 512, 476]


# ==============================================================================
# 3. Loyal-6GB `_eval_stride` & `mtp.py` Adaptive Chunking / Cache Clear Tests
# ==============================================================================


def test_loyal_eval_stride_selection_and_cadence() -> None:
    """`LoyalQwen38Model` picks `_eval_stride=4` on >=24 GiB Macs and `2` on <24 GiB Macs."""
    cfg = CoastlineQwen38Config(
        vocab_size=256,
        hidden_size=1024,
        intermediate_size=1024,
        num_hidden_layers=9,
        num_attention_heads=8,
        num_key_value_heads=4,
        head_dim=128,
        full_attention_interval=4,
        linear_key_head_dim=128,
        linear_value_head_dim=128,
        linear_num_key_heads=8,
        linear_num_value_heads=8,
    )
    signs_1024 = mx.ones((1024,), dtype=mx.float32)
    mx.eval(signs_1024)

    with mock.patch.object(loyal_model_mod, "_host_memory_gib", return_value=32.0):
        m32 = LoyalQwen38Model(cfg, signs_1024, signs_1024, signs_1024)
        assert m32._eval_stride == 4

    with mock.patch.object(loyal_model_mod, "_host_memory_gib", return_value=24.0):
        m24 = LoyalQwen38Model(cfg, signs_1024, signs_1024, signs_1024)
        assert m24._eval_stride == 4

    with mock.patch.object(loyal_model_mod, "_host_memory_gib", return_value=18.0):
        m18 = LoyalQwen38Model(cfg, signs_1024, signs_1024, signs_1024)
        assert m18._eval_stride == 2

    with mock.patch.object(loyal_model_mod, "_host_memory_gib", return_value=16.0):
        m16 = LoyalQwen38Model(cfg, signs_1024, signs_1024, signs_1024)
        assert m16._eval_stride == 2

    # Verify actual mid-trunk eval count in `forward_hidden` for seq_len=80 (> 72) vs seq_len=64 (<= 72).
    class _DummyLoyalLayer:
        def __init__(self, is_linear: bool) -> None:
            self.is_linear = is_linear
            self.attn_norm_w = mx.ones((1024,), dtype=mx.float32)

        def __call__(self, h: mx.array, *, return_pair: bool = False, **_kwargs: Any):
            if return_pair:
                return h, mx.zeros_like(h)
            return h

    def _count_mid_evals(model: LoyalQwen38Model, seq_len: int) -> int:
        model.layers = [_DummyLoyalLayer(i % 4 != 3) for i in range(9)]
        # Warm up cached `_eps_scalar(rms_norm_eps)` in `loyal.kernels` so only mid-trunk evals are counted.
        warm_emb = mx.zeros((1, 1, 1024), dtype=mx.bfloat16)
        mx.eval(model.forward_hidden(mx.zeros((1, 1), dtype=mx.int32), input_embeddings=warm_emb))

        emb = mx.zeros((1, seq_len, 1024), dtype=mx.bfloat16)
        mx.eval(emb)
        calls = 0
        real_eval = mx.eval

        def _spy(*args: Any, **kwargs: Any):
            nonlocal calls
            calls += 1
            return real_eval(*args, **kwargs)

        with mock.patch.object(loyal_model_mod.mx, "eval", side_effect=_spy):
            out = model.forward_hidden(mx.zeros((1, seq_len), dtype=mx.int32), input_embeddings=emb)
        mx.eval(out)
        return calls

    # 9 layers -> idx in 0..7 hit the `idx + 1 < n_layers` branch:
    # stride=4 -> idx=3, 7 (2 evals); stride=2 -> idx=1, 3, 5, 7 (4 evals); seq_len<=72 -> 0 evals.
    assert _count_mid_evals(m32, 80) == 2
    assert _count_mid_evals(m18, 80) == 4
    assert _count_mid_evals(m32, 64) == 0


def test_mtp_adaptive_prefill_step_size_and_cache_clear() -> None:
    with mock.patch.object(mtp_mod, "_phys_mem_gib", return_value=32.0):
        assert _resolve_prefill_step_size(None) == (1024, False)
        assert _resolve_prefill_step_size(384) == (384, False)

    with mock.patch.object(mtp_mod, "_phys_mem_gib", return_value=20.0):
        assert _resolve_prefill_step_size(None) == (256, True)

    with mock.patch.object(mtp_mod, "_phys_mem_gib", return_value=18.0):
        assert _resolve_prefill_step_size(None) == (256, True)

    with mock.patch.object(mtp_mod, "_phys_mem_gib", return_value=16.0):
        assert _resolve_prefill_step_size(None) == (256, True)

    # Inter-chunk cache-clearing policy:
    # - low_mem=True -> always clear
    # - low_mem=False -> clear only when cache memory > 2.5e9 bytes
    with mock.patch.object(mtp_mod.mx, "clear_cache") as mock_clear, mock.patch.object(
        mtp_mod.mx, "get_cache_memory", return_value=0
    ):
        _maybe_clear_prefill_cache(low_mem=True)
        assert mock_clear.call_count == 1

    with mock.patch.object(mtp_mod.mx, "clear_cache") as mock_clear, mock.patch.object(
        mtp_mod.mx, "get_cache_memory", return_value=1.0e9
    ):
        _maybe_clear_prefill_cache(low_mem=False)
        assert mock_clear.call_count == 0

    with mock.patch.object(mtp_mod.mx, "clear_cache") as mock_clear, mock.patch.object(
        mtp_mod.mx, "get_cache_memory", return_value=3.0e9
    ):
        _maybe_clear_prefill_cache(low_mem=False)
        assert mock_clear.call_count == 1


@pytest.mark.parametrize("model_cls_name", ["CoastlineQwen38Model", "LoyalQwen38Model"])
def test_mtp_speculative_stream_generate_adaptive_chunks(model_cls_name: str) -> None:
    """Both `CoastlineQwen38Model` and `LoyalQwen38Model` get 1024-token chunks on >=20 GiB Macs."""

    class _DummyLayerCache:
        state: List[mx.array] = []

    def _make_stub_model():
        class _Base:
            config = SimpleNamespace(vocab_size=64)

            def __init__(self) -> None:
                self.chunk_lens: List[int] = []

            def make_cache(self) -> List[_DummyLayerCache]:
                return [_DummyLayerCache()]

            def embed_tokens(self, ids: mx.array) -> mx.array:
                return mx.zeros((1, int(ids.shape[1]), 16), dtype=mx.float32)

            def forward_hidden(self, ids: mx.array, cache: Any = None, variant: str = "auto") -> mx.array:
                del cache, variant
                seq_len = int(ids.shape[1])
                self.chunk_lens.append(seq_len)
                return mx.zeros((1, seq_len, 16), dtype=mx.float32)

            def lm_head(self, hidden: mx.array, variant: str = "auto") -> mx.array:
                del variant
                return mx.zeros((1, int(hidden.shape[1]), 64), dtype=mx.float32)

        cls = type(model_cls_name, (_Base,), {})
        return cls()

    class _DummyDrafter:
        def make_cache(self) -> List[_DummyLayerCache]:
            return [_DummyLayerCache()]

        def prefill(self, target_model: Any, chunk: mx.array, h_chunk: mx.array, mtp_cache: Any) -> None:
            del target_model, chunk, h_chunk, mtp_cache

        def step_hidden(self, emb: mx.array, h: mx.array, mtp_cache: Any) -> mx.array:
            del emb, mtp_cache
            return h

    prompt = list(range(1500))

    with mock.patch.object(mtp_mod, "_phys_mem_gib", return_value=32.0):
        m_hi = _make_stub_model()
        steps = list(
            speculative_stream_generate(
                m_hi, _DummyDrafter(), prompt, max_tokens=1, temp=0.0, shortlist_size=0
            )
        )
        assert len(steps) == 1
        assert m_hi.chunk_lens == [1024, 476]

    with mock.patch.object(mtp_mod, "_phys_mem_gib", return_value=16.0):
        m_lo = _make_stub_model()
        steps = list(
            speculative_stream_generate(
                m_lo, _DummyDrafter(), prompt, max_tokens=1, temp=0.0, shortlist_size=0
            )
        )
        assert len(steps) == 1
        assert m_lo.chunk_lens == [256, 256, 256, 256, 256, 220]


@pytest.mark.parametrize("tail_absorb_last_only", [True, False])
def test_stream_generate_tokens_adaptive_chunks(tail_absorb_last_only: bool) -> None:
    """`stream_generate_tokens` defaults to 1024-token chunks on >=20 GiB and 512 on <20 GiB."""

    class _DummyLayerCache:
        state: List[mx.array] = []

    class _RecordingModel:
        _supports_tail_absorb_last_only = tail_absorb_last_only

        def __init__(self) -> None:
            self.prefill_chunks: List[int] = []
            self.call_chunks: List[int] = []

        def make_cache(self) -> List[_DummyLayerCache]:
            return [_DummyLayerCache()]

        def forward_hidden(self, ids: mx.array, cache: Any = None, variant: str = "auto") -> mx.array:
            del cache, variant
            seq_len = int(ids.shape[1])
            self.prefill_chunks.append(seq_len)
            return mx.zeros((1, seq_len, 16), dtype=mx.float32)

        def __call__(
            self,
            ids: mx.array,
            cache: Any = None,
            last_only: bool = False,
            variant: str = "auto",
        ) -> mx.array:
            del cache, last_only, variant
            seq_len = int(ids.shape[1])
            self.call_chunks.append(seq_len)
            return mx.zeros((1, 1, 64), dtype=mx.float32)

    prompt = list(range(1500))

    with mock.patch.object(mtp_mod, "_phys_mem_gib", return_value=32.0):
        m_hi = _RecordingModel()
        steps = list(stream_generate_tokens(m_hi, prompt, max_tokens=1, temp=0.0))
        assert len(steps) == 1
        if tail_absorb_last_only:
            assert m_hi.prefill_chunks == [1024]
            assert m_hi.call_chunks == [476]
        else:
            assert m_hi.prefill_chunks == [1024, 475]
            assert m_hi.call_chunks == [1]

    with mock.patch.object(mtp_mod, "_phys_mem_gib", return_value=16.0):
        m_lo = _RecordingModel()
        steps = list(stream_generate_tokens(m_lo, prompt, max_tokens=1, temp=0.0))
        assert len(steps) == 1
        if tail_absorb_last_only:
            assert m_lo.prefill_chunks == [256, 256, 256, 256, 256]
            assert m_lo.call_chunks == [220]
        else:
            assert m_lo.prefill_chunks == [256, 256, 256, 256, 256, 219]
            assert m_lo.call_chunks == [1]
