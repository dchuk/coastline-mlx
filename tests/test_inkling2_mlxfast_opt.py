"""Unit & numerical parity tests for Inkling-2-Mini M1 Pro G13 `mlxfast-qwen4` kernel upgrades:

1. Single-launch GPU deterministic stable MoE counting sort (`inkling_moe_count_sort`, `COASTLINE_INKLING_COUNT_SORT`).
2. Last-visit MoE tail narrowing on `last_only=True` (`COASTLINE_TAIL_NARROW`), preserving exact KV & 4-tap conv state.
3. Fast TQ4 global KV decode & fused 1-launch Flash Prefill (`COASTLINE_TQ4_FAST`: HW `fast::exp2`, coalesced
   `ushort`/`uint2`/`half4` loads, `TK=4/2` prefetch, and 1-pass short-context `<= 256` decode).
"""

from __future__ import annotations

from typing import Dict, List, Optional
from unittest import mock

import mlx.core as mx
import numpy as np
import pytest

from coastline_mlx.inkling2.basis import unitary_small_mx
from coastline_mlx.inkling2.fused import (
    flash_prefill_gqa_rel_sink,
    gqa_online_decode_rel,
)
from coastline_mlx.inkling2.gemv import (
    BYTES_PER_BLOCK,
    build_expert_arena_index,
)
from coastline_mlx.inkling2.kv_tq4 import (
    TQ4VisitKVCache,
    tq4_inkling_decode,
    tq4_inkling_prefill,
)
from coastline_mlx.inkling2.model import (
    CoastlineInkling2Cache,
    CoastlineInkling2Config,
    CoastlineInkling2Layer,
    CoastlineInkling2Model,
    CoastlineVariableMoEProj,
    inkling_moe_count_sort,
)


def _cos_sim_and_rel_l2(a: mx.array, b: mx.array) -> tuple[float, float]:
    af = np.asarray(a.astype(mx.float32), dtype=np.float64).reshape(-1)
    bf = np.asarray(b.astype(mx.float32), dtype=np.float64).reshape(-1)
    na = float(np.linalg.norm(af))
    nb = float(np.linalg.norm(bf))
    assert na > 0.0 and nb > 0.0
    cos = float(np.dot(af, bf) / (na * nb))
    rel = float(np.linalg.norm(af - bf) / nb)
    return cos, rel


def _compute_rel_logits_global(
    r_raw: mx.array,
    rel_scale: mx.array,
    rel_proj_t: mx.array,
    q_start_abs: int,
) -> mx.array:
    """Exact Inkling global rel_logits: L2-clip(8.0) -> bf16 -> log_scale -> bf16 -> @ rel_proj_t.T."""
    t = int(r_raw.shape[0])
    rf = r_raw.astype(mx.float32) * rel_scale[None, :, :].astype(mx.float32)
    norm = mx.sqrt(mx.sum(rf * rf, axis=-1, keepdims=True))
    fac = mx.minimum(8.0 / (norm + 1e-6), 1.0)
    r_clip = (rf * fac).astype(mx.bfloat16)
    pos = mx.arange(q_start_abs, q_start_abs + t, dtype=mx.int32)
    tau = 1.0 + 0.1 * mx.log(mx.maximum((pos.astype(mx.float32) + 1.0) / 8192.0, 1.0))
    r_ls = (r_clip.astype(mx.float32) * tau[:, None, None]).astype(mx.bfloat16)
    return r_ls.astype(mx.float32) @ rel_proj_t.T


# ==============================================================================
# 1. Single-Launch GPU MoE Counting Sort (`inkling_moe_count_sort`)
# ==============================================================================


@pytest.mark.parametrize("t_len", [384, 512, 1024])
@pytest.mark.parametrize("dist_kind", ["uniform", "skewed_zero_and_hot", "single_expert"])
def test_inkling_moe_count_sort_bit_exact_random_and_skewed(t_len: int, dist_kind: str) -> None:
    """Verify bit-exact parity (`sorted_e`, `tok_idx`, `inv_order`, scatter-gather) vs `mx.argsort`."""
    rng = np.random.default_rng(1000 + t_len + hash(dist_kind) % 97)
    n_experts = 128
    n_slots = t_len * 8

    if dist_kind == "uniform":
        flat_np = rng.integers(0, n_experts, size=(n_slots,), dtype=np.uint32)
    elif dist_kind == "skewed_zero_and_hot":
        # Experts 0..19 get strictly 0 tokens; expert 42 gets > 500 tokens (up to ~1200); rest in 20..127.
        flat_np = rng.integers(20, n_experts, size=(n_slots,), dtype=np.uint32)
        hot_count = min(n_slots // 2, 1200)
        assert hot_count > 500
        hot_pos = rng.choice(n_slots, size=hot_count, replace=False)
        flat_np[hot_pos] = 42
        # Guarantee expert 127 also has tokens and expert 25 has 0 tokens.
        flat_np[flat_np == 25] = 127
    else:
        # Degenerate all-slots-to-one-expert distribution (127 empty experts, >3000 slots on expert 7).
        flat_np = np.full((n_slots,), 7, dtype=np.uint32)

    flat_e = mx.array(flat_np, dtype=mx.uint32)
    sorted_e, tok_idx, inv_order = inkling_moe_count_sort(flat_e, n_experts=n_experts)

    ref_order = mx.argsort(flat_e)
    ref_sorted_e = flat_e[ref_order].astype(mx.uint32)
    ref_tok_idx = (ref_order // 8).astype(mx.uint32)
    ref_inv_order = mx.argsort(ref_order).astype(mx.uint32)

    # Full scatter-gather roundtrip parity (simulates xs[tok_idx] -> expert op -> dc[inv_order])
    x_tok = mx.array(rng.standard_normal((t_len, 16)).astype(np.float32))
    expert_scales = mx.array(rng.uniform(0.5, 1.5, size=(n_experts, 16)).astype(np.float32))
    got_gathered = x_tok[tok_idx] * expert_scales[sorted_e]
    got_out = got_gathered[inv_order].reshape(t_len, 8, 16)
    ref_gathered = x_tok[ref_tok_idx] * expert_scales[ref_sorted_e]
    ref_out = ref_gathered[ref_inv_order].reshape(t_len, 8, 16)

    mx.eval(sorted_e, tok_idx, inv_order, ref_sorted_e, ref_tok_idx, ref_inv_order, got_out, ref_out)

    assert sorted_e.dtype == mx.uint32 and tok_idx.dtype == mx.uint32 and inv_order.dtype == mx.uint32
    assert mx.array_equal(sorted_e, ref_sorted_e).item()
    assert mx.array_equal(tok_idx, ref_tok_idx).item()
    assert mx.array_equal(inv_order, ref_inv_order).item()
    assert mx.array_equal(got_out, ref_out).item()


def test_inkling_moe_count_sort_edge_sizes_and_validation() -> None:
    """Verify edge lengths (0, 1, 255, 256, 257, 16384), E=256 boundary, and fail-closed validation."""
    rng = np.random.default_rng(2027)

    # Empty input
    s0, t0, i0 = inkling_moe_count_sort(mx.zeros((0,), dtype=mx.uint32), n_experts=128)
    assert s0.shape == (0,) and t0.shape == (0,) and i0.shape == (0,)

    for n_slots, n_exp in [(1, 128), (255, 128), (256, 128), (257, 128), (2048, 256), (16384, 128)]:
        flat_e = mx.array(rng.integers(0, n_exp, size=(n_slots,), dtype=np.uint32))
        se, ti, inv = inkling_moe_count_sort(flat_e, n_experts=n_exp)
        order = mx.argsort(flat_e)
        ref_se = flat_e[order].astype(mx.uint32)
        ref_ti = (order // 8).astype(mx.uint32)
        ref_inv = mx.argsort(order).astype(mx.uint32)
        mx.eval(se, ti, inv, ref_se, ref_ti, ref_inv)
        assert mx.array_equal(se, ref_se).item()
        assert mx.array_equal(ti, ref_ti).item()
        assert mx.array_equal(inv, ref_inv).item()

    with pytest.raises(ValueError, match="n_experts"):
        inkling_moe_count_sort(mx.zeros((8,), dtype=mx.uint32), n_experts=0)
    with pytest.raises(ValueError, match="n_experts"):
        inkling_moe_count_sort(mx.zeros((8,), dtype=mx.uint32), n_experts=257)
    with pytest.raises(ValueError, match="16384"):
        inkling_moe_count_sort(mx.zeros((16385,), dtype=mx.uint32), n_experts=128)


def test_inkling_moe_count_sort_layer_prefill_integration(monkeypatch) -> None:
    """Verify `CoastlineInkling2Layer._run_moe_down_rot` at T=384 is 0.0 bit-exact between COUNT_SORT=1 and 0."""
    rng = np.random.default_rng(3031)
    cfg = CoastlineInkling2Config()
    luts = mx.array(rng.standard_normal((16, 4096)).astype(np.float16) * 0.2)

    def _make_arena(out_dim: int, in_dim: int) -> CoastlineVariableMoEProj:
        chunks, offs, rids, cids = [], [], [], []
        cur = 0
        for e in range(cfg.n_routed_experts):
            rid = 0  # 0.75 bpw keeps test RAM compact (~95 MB) while exercising full 128-expert path
            bpb = BYTES_PER_BLOCK[rid]
            arr = rng.integers(0, 256, size=((out_dim // 16) * (in_dim // 16) * bpb,), dtype=np.uint8)
            chunks.append(arr)
            offs.append(cur)
            cur += arr.size
            rids.append(rid)
            cids.append(e % 16)
        return CoastlineVariableMoEProj(
            arena=mx.array(np.concatenate(chunks), dtype=mx.uint8),
            offsets=mx.array(offs, dtype=mx.uint32),
            rates=mx.array(rids, dtype=mx.uint8),
            cids=mx.array(cids, dtype=mx.uint8),
            luts=luts,
            row_alpha=mx.array(rng.uniform(0.5, 1.5, size=(cfg.n_routed_experts, out_dim)).astype(np.float16)),
            pass_row_alpha=None,
            out_dim=out_dim,
            in_dim=in_dim,
        )

    lyr = CoastlineInkling2Layer.__new__(CoastlineInkling2Layer)
    lyr.cfg = cfg
    lyr.router_w = mx.array(rng.standard_normal((cfg.n_routed_experts, 2304)).astype(np.float16) * 0.1).astype(mx.bfloat16)
    lyr.router_b = mx.array(rng.standard_normal((cfg.n_routed_experts,)).astype(np.float32) * 0.05)
    lyr._all_experts = mx.arange(cfg.n_routed_experts, dtype=mx.uint32)
    lyr._low_mem_prefill = False
    lyr.moe_gate = _make_arena(1152, 2304)
    lyr.moe_up = _make_arena(1152, 2304)
    lyr.moe_down = _make_arena(2304, 1152)
    lyr.moe_mid_signs = mx.array(rng.choice([-1.0, 1.0], size=(1152,)).astype(np.float32))

    t_len = 384
    m_raw = mx.array(rng.standard_normal((t_len, 2304)).astype(np.float16) * 0.2).astype(mx.bfloat16)
    m_mix = mx.array(rng.standard_normal((t_len, 2304)).astype(np.float16) * 0.2).astype(mx.bfloat16)

    monkeypatch.setenv("COASTLINE_INKLING_G13_PREFILL", "1")
    monkeypatch.setenv("COASTLINE_INKLING_COUNT_SORT", "0")
    out_ref, rw_ref = lyr._run_moe_down_rot(m_raw, m_mix, pass_id=0)

    monkeypatch.setenv("COASTLINE_INKLING_COUNT_SORT", "1")
    out_cs, rw_cs = lyr._run_moe_down_rot(m_raw, m_mix, pass_id=0)
    mx.eval(out_ref, rw_ref, out_cs, rw_cs)

    assert float(mx.max(mx.abs(rw_ref - rw_cs)).item()) == 0.0
    assert float(mx.max(mx.abs(out_ref - out_cs)).item()) == 0.0

    monkeypatch.setenv("COASTLINE_INKLING_COUNT_SORT", "bogus")
    with pytest.raises(ValueError, match="COASTLINE_INKLING_COUNT_SORT"):
        lyr._run_moe_down_rot(m_raw, m_mix, pass_id=0)


# ==============================================================================
# 2. Last-Visit MoE Tail Narrowing (`COASTLINE_TAIL_NARROW`)
# ==============================================================================


class _FastMockEarlyLayer:
    """Fast deterministic mock for visits 0..46 so visit 47 runs a 100% real `CoastlineInkling2Layer`."""

    def __init__(self, layer_idx: int, cfg: CoastlineInkling2Config) -> None:
        self.layer_idx = layer_idx
        self.is_block_boundary = (layer_idx % cfg.n_layers_per_attn_res_block) == 0
        self._scale = float(0.985 - 0.001 * (layer_idx % 7))
        self._bias = float(0.005 * ((layer_idx % 5) - 2))

    def __call__(
        self,
        hidden: mx.array,
        blocks: List[mx.array],
        cache: CoastlineInkling2Cache,
        visit_idx: int,
        pass_id: int,
        *,
        messages: Optional[mx.array] = None,
        persistent_80tg: bool = False,
        meta_local: Optional[mx.array] = None,
        meta_global: Optional[mx.array] = None,
        u12_t: Optional[mx.array] = None,
        u36_t: Optional[mx.array] = None,
        low_mem: Optional[bool] = None,
        mlp_tail_only: int = 0,
    ) -> mx.array:
        assert mlp_tail_only == 0, f"Only the final visit may narrow, got mlp_tail_only={mlp_tail_only} on visit {visit_idx}"
        t = int(hidden.shape[0])
        kv = cache.kv[visit_idx]
        kv.offset += t
        if kv.is_ring:
            kv.ring_ptr = (kv.ring_ptr + t) & (kv.window - 1)
        out = hidden.astype(mx.float32) * self._scale + self._bias
        if messages is not None:
            out = out + messages[:, 0, :].astype(mx.float32) * 0.01
        return out.astype(mx.bfloat16)


def _build_synthetic_48visit_model_with_real_last_layer(seed: int = 4041) -> CoastlineInkling2Model:
    """Build a 48-visit `CoastlineInkling2Model` where visit 47 (L23) is a real `CoastlineInkling2Layer`."""
    rng = np.random.default_rng(seed)
    cfg = CoastlineInkling2Config()
    lid = cfg.num_hidden_layers - 1  # 23 (global Coda layer, visit 47)
    H, I, Q_DIM, KV_DIM = cfg.hidden_size, cfg.intermediate_size, 3072, 1024

    tensors: Dict[str, mx.array] = {
        f"attn.{lid}.perm": mx.array(rng.permutation(H).astype(np.int16)),
        f"moe.{lid}.perm": mx.array(rng.permutation(H).astype(np.int16)),
    }
    for nm, (mo, ni) in (
        ("q", (Q_DIM, H)),
        ("g", (Q_DIM, H)),
        ("k", (KV_DIM, H)),
        ("v", (KV_DIM, H)),
        ("o", (H, Q_DIM)),
    ):
        n_bytes = (mo // 16) * (ni // 16) * 96
        tensors[f"attn.{lid}.{nm}.bits"] = mx.array(rng.integers(0, 256, size=(n_bytes,), dtype=np.uint8))
        tensors[f"attn.{lid}.{nm}.lut"] = mx.array((rng.standard_normal(4096) * 0.05).astype(np.float16))
        tensors[f"attn.{lid}.{nm}.row_alpha"] = mx.array(rng.uniform(0.5, 1.2, size=(mo,)).astype(np.float16))

    # Use file rate code 5 (0.75 bpw = 24B/block) so synthetic L23 fits in ~115 MB RAM while testing real AoSoA MoE.
    raw_rates: Dict[str, np.ndarray] = {}
    moe_luts = mx.array((rng.standard_normal((16, 4096)) * 0.05).astype(np.float16))
    for nm, (mo, ni) in (("gate", (I, H)), ("up", (I, H)), ("down", (H, I))):
        rates_np = np.full((cfg.n_routed_experts,), 5, dtype=np.uint8)
        raw_rates[nm] = rates_np
        _, _, tot_b = build_expert_arena_index(rates_np, mo, ni)
        tensors[f"moe.{lid}.{nm}.bits"] = mx.array(rng.integers(0, 256, size=(tot_b,), dtype=np.uint8))
        tensors[f"moe.{lid}.{nm}.cid"] = mx.array(np.arange(cfg.n_routed_experts, dtype=np.uint8) % 16)
        tensors[f"moe.{lid}.{nm}.lut"] = moe_luts
        tensors[f"moe.{lid}.{nm}.row_alpha"] = mx.array(
            rng.uniform(0.5, 1.2, size=(cfg.n_routed_experts, mo)).astype(np.float16)
        )

    p = f"p.model.layers.{lid}."
    tensors[p + "attention_input.query"] = mx.array((rng.standard_normal((3, H)) * 0.1).astype(np.float32))
    tensors[p + "mlp_input.query"] = mx.array((rng.standard_normal((H,)) * 0.1).astype(np.float32))
    for w_name in ("q_input_layernorm", "k_input_layernorm", "v_input_layernorm", "post_attention_layernorm"):
        tensors[p + f"{w_name}.weight"] = mx.array(rng.uniform(0.8, 1.2, size=(H,)).astype(np.float16)).astype(mx.bfloat16)
    tensors[p + "self_attn.q_proj.norm.scale"] = mx.array(rng.uniform(0.8, 1.2, size=(24, 128)).astype(np.float32))
    tensors[p + "self_attn.relative_position_bias.linear.weight"] = mx.array(
        (rng.standard_normal((384, H)) * 0.05).astype(np.float16)
    ).astype(mx.bfloat16)
    tensors[p + "self_attn.sink_proj.weight"] = mx.array(
        (rng.standard_normal((24, H)) * 0.05).astype(np.float16)
    ).astype(mx.bfloat16)
    tensors[p + "self_attn.relative_position_bias.norm.scale"] = mx.array(
        rng.uniform(0.8, 1.2, size=(24, 16)).astype(np.float32)
    )
    tensors[p + "self_attn.relative_position_bias.proj"] = mx.array(
        (rng.standard_normal((16, 1024)) * 0.1).astype(np.float32)
    )
    for kv_nm in ("k", "v"):
        tensors[p + f"self_attn.{kv_nm}_proj.sconv.static_weight"] = mx.array(
            (rng.standard_normal((4, KV_DIM)) * 0.2).astype(np.float32)
        )
        tensors[p + f"self_attn.{kv_nm}_proj.sconv.weight_proj.weight"] = mx.array(
            (rng.standard_normal((32, H)) * 0.05).astype(np.float16)
        ).astype(mx.bfloat16)
    tensors[p + "post_attention_convolution.conv1d.weight"] = mx.array(
        (rng.standard_normal((H, 4)) * 0.25).astype(np.float32)
    )
    tensors[p + "post_mlp_convolution.conv1d.weight"] = mx.array(
        (rng.standard_normal((H, 4)) * 0.25).astype(np.float32)
    )
    tensors[p + "mlp.gate.weight"] = mx.array(
        (rng.standard_normal((cfg.n_routed_experts, H)) * 0.08).astype(np.float16)
    ).astype(mx.bfloat16)
    tensors[p + "mlp.gate.e_score_correction_bias"] = mx.array(
        (rng.standard_normal((cfg.n_routed_experts,)) * 0.05).astype(np.float32)
    )

    real_last = CoastlineInkling2Layer(lid, cfg, tensors, raw_rates)
    mx.eval(real_last.arrays())

    model = CoastlineInkling2Model.__new__(CoastlineInkling2Model)
    model.config = cfg
    model.persistent_80tg = False
    model.kv_quant = "fp16"
    model.max_ram_gb = None
    model.schedule = cfg.visit_schedule()
    model._u12_t = unitary_small_mx(12, transpose=True)
    model._u36_t = unitary_small_mx(36, transpose=True)
    model.final_input_query = mx.array((rng.standard_normal((H,)) * 0.1).astype(np.float32))
    model.final_norm_w = mx.array(rng.uniform(0.8, 1.2, size=(H,)).astype(np.float16)).astype(mx.bfloat16)
    model.message_query = mx.array((rng.standard_normal((12, 4, H)) * 0.1).astype(np.float32))
    model.message_query_flat = model.message_query.reshape(48, H)
    model.layers = [_FastMockEarlyLayer(i, cfg) for i in range(lid)] + [real_last]

    embed_tbl = mx.array((rng.standard_normal((256, H)) * 0.3).astype(np.float16)).astype(mx.bfloat16)
    model.embed = lambda ids: embed_tbl[ids.reshape(-1) % 256]  # type: ignore[method-assign]
    mx.eval(embed_tbl, model.final_input_query, model.final_norm_w, model.message_query_flat)
    return model


@pytest.fixture(scope="module")
def synthetic_inkling_48visit_model() -> CoastlineInkling2Model:
    return _build_synthetic_48visit_model_with_real_last_layer(seed=4041)


@pytest.mark.parametrize("t_cur", [32, 64])
def test_last_visit_tail_narrowing_real_layer_and_exact_causality(
    synthetic_inkling_48visit_model: CoastlineInkling2Model,
    t_cur: int,
    monkeypatch,
) -> None:
    """Verify visit-47 tail narrowing preserves bit-exact KV/attn_conv, exact 4-tap mlp_conv, and h_fin[-1:]."""
    model = synthetic_inkling_48visit_model
    ids = mx.arange(1, t_cur + 1, dtype=mx.int32)
    next_tok = mx.array([t_cur + 7], dtype=mx.int32)

    # 1) Real AoSoA Layer 23 comparison: COASTLINE_TAIL_NARROW=1 (t=4 FP32 smallb) vs 0 (full T FP16 prefill)
    cache_ref = model.make_cache(kv_quant="fp16")
    monkeypatch.setenv("COASTLINE_TAIL_NARROW", "0")
    h_ref, taps_ref = model.forward_hidden(ids, cache=cache_ref, last_only=True, capture_taps=False)
    h_dec_ref, _ = model.forward_hidden(next_tok, cache=cache_ref, last_only=True, capture_taps=False)

    cache_got = model.make_cache(kv_quant="fp16")
    monkeypatch.setenv("COASTLINE_TAIL_NARROW", "1")
    h_got, taps_got = model.forward_hidden(ids, cache=cache_got, last_only=True, capture_taps=False)
    h_dec_got, _ = model.forward_hidden(next_tok, cache=cache_got, last_only=True, capture_taps=False)

    mx.eval(
        h_ref, h_got, h_dec_ref, h_dec_got,
        cache_ref.kv[47].k, cache_ref.kv[47].v, cache_got.kv[47].k, cache_got.kv[47].v,
        cache_ref.k_conv[47], cache_ref.v_conv[47], cache_ref.attn_conv[47], cache_ref.mlp_conv[47],
        cache_got.k_conv[47], cache_got.v_conv[47], cache_got.attn_conv[47], cache_got.mlp_conv[47],
    )

    assert taps_ref is None and taps_got is None
    assert h_got.shape == (1, 2304) and h_got.dtype == mx.bfloat16
    assert cache_got.kv[47].offset == t_cur + 1 and cache_ref.kv[47].offset == t_cur + 1

    # Attention KV and short-convs over the prefill tokens [0:t_cur] are 0.0 bit-exact!
    assert float(mx.max(mx.abs(cache_got.kv[47].k[:t_cur] - cache_ref.kv[47].k[:t_cur])).item()) == 0.0
    assert float(mx.max(mx.abs(cache_got.kv[47].v[:t_cur] - cache_ref.kv[47].v[:t_cur])).item()) == 0.0

    # Re-check pre-decode conv/KV states directly right after prefill
    cache_pf_ref = model.make_cache(kv_quant="fp16")
    monkeypatch.setenv("COASTLINE_TAIL_NARROW", "0")
    h_pf_ref, _ = model.forward_hidden(ids, cache=cache_pf_ref, last_only=True, capture_taps=False)

    cache_pf_got = model.make_cache(kv_quant="fp16")
    monkeypatch.setenv("COASTLINE_TAIL_NARROW", "1")
    h_pf_got, _ = model.forward_hidden(ids, cache=cache_pf_got, last_only=True, capture_taps=False)
    mx.eval(
        h_pf_ref, h_pf_got,
        cache_pf_ref.kv[47].k, cache_pf_ref.kv[47].v, cache_pf_got.kv[47].k, cache_pf_got.kv[47].v,
        cache_pf_ref.k_conv[47], cache_pf_ref.v_conv[47], cache_pf_ref.attn_conv[47], cache_pf_ref.mlp_conv[47],
        cache_pf_got.k_conv[47], cache_pf_got.v_conv[47], cache_pf_got.attn_conv[47], cache_pf_got.mlp_conv[47],
    )
    assert float(mx.max(mx.abs(cache_pf_got.kv[47].k[:t_cur] - cache_pf_ref.kv[47].k[:t_cur])).item()) == 0.0
    assert float(mx.max(mx.abs(cache_pf_got.kv[47].v[:t_cur] - cache_pf_ref.kv[47].v[:t_cur])).item()) == 0.0
    assert float(mx.max(mx.abs(cache_pf_got.k_conv[47] - cache_pf_ref.k_conv[47])).item()) == 0.0
    assert float(mx.max(mx.abs(cache_pf_got.v_conv[47] - cache_pf_ref.v_conv[47])).item()) == 0.0
    assert float(mx.max(mx.abs(cache_pf_got.attn_conv[47] - cache_pf_ref.attn_conv[47])).item()) == 0.0

    # Narrowed t=4 uses exact FP32 smallb while full T=32/64 uses FP16 SGMM/gather_mm -> tight parity!
    cos_h, rel_h = _cos_sim_and_rel_l2(h_pf_got, h_pf_ref)
    cos_m, rel_m = _cos_sim_and_rel_l2(cache_pf_got.mlp_conv[47], cache_pf_ref.mlp_conv[47])
    cos_d, rel_d = _cos_sim_and_rel_l2(h_dec_got, h_dec_ref)
    assert cos_h > 0.9999 and rel_h < 5e-3, f"t_cur={t_cur} h_fin cos={cos_h:.6f} rel={rel_h:.6f}"
    assert cos_m > 0.9999 and rel_m < 5e-3, f"t_cur={t_cur} mlp_conv cos={cos_m:.6f} rel={rel_m:.6f}"
    assert cos_d > 0.9999 and rel_d < 5e-3, f"t_cur={t_cur} next_dec cos={cos_d:.6f} rel={rel_d:.6f}"

    # 2) Exact 4-tap causality proof: poisoning prior mlp_conv[47] with 999.0 has 0.0 effect on tail-narrowed output!
    cache_poison = model.make_cache(kv_quant="fp16")
    cache_poison.mlp_conv[47] = mx.full((3, 2304), 999.0, dtype=mx.float32)
    monkeypatch.setenv("COASTLINE_TAIL_NARROW", "1")
    h_poison, _ = model.forward_hidden(ids, cache=cache_poison, last_only=True, capture_taps=False)
    mx.eval(h_poison, cache_poison.mlp_conv[47])
    assert float(mx.max(mx.abs(h_poison.astype(mx.float32) - h_pf_got.astype(mx.float32))).item()) == 0.0
    assert float(mx.max(mx.abs(cache_poison.mlp_conv[47] - cache_pf_got.mlp_conv[47])).item()) == 0.0

    # 3) Exact 0.0 bit-identity of narrowing math when MoE uses uniform per-token FP32 precision
    last_lyr = model.layers[23]
    orig_moe = last_lyr._run_moe_down_rot

    def _per_token_fp32_moe(m_raw: mx.array, m_mix: mx.array, pass_id: int, **kwargs):
        # Run exact t=1 FP32 AoSoA b1 on every row so full-T and tail-4 share identical FP32 arithmetic.
        n_tok = int(m_raw.shape[0])
        dns, rws = [], []
        for i in range(n_tok):
            dn_i, rw_i = orig_moe(m_raw[i : i + 1], m_mix[i : i + 1], pass_id, **kwargs)
            dns.append(dn_i)
            rws.append(rw_i)
        return mx.concatenate(dns, axis=0), mx.concatenate(rws, axis=0)

    monkeypatch.setattr(last_lyr, "_run_moe_down_rot", _per_token_fp32_moe)
    c_exact0 = model.make_cache(kv_quant="fp16")
    monkeypatch.setenv("COASTLINE_TAIL_NARROW", "0")
    h_ex0, _ = model.forward_hidden(ids, cache=c_exact0, last_only=True, capture_taps=False)

    c_exact1 = model.make_cache(kv_quant="fp16")
    monkeypatch.setenv("COASTLINE_TAIL_NARROW", "1")
    h_ex1, _ = model.forward_hidden(ids, cache=c_exact1, last_only=True, capture_taps=False)
    mx.eval(h_ex0, h_ex1, c_exact0.mlp_conv[47], c_exact1.mlp_conv[47], c_exact0.attn_conv[47], c_exact1.attn_conv[47])
    assert float(mx.max(mx.abs(h_ex1.astype(mx.float32) - h_ex0.astype(mx.float32))).item()) < 1e-4
    assert float(mx.max(mx.abs(c_exact1.mlp_conv[47] - c_exact0.mlp_conv[47])).item()) < 1e-4
    assert float(mx.max(mx.abs(c_exact1.attn_conv[47] - c_exact0.attn_conv[47])).item()) == 0.0

    # 4) Guard checks: capture_taps=True and last_only=False MUST NOT narrow (0.0 bit-exact vs TAIL_NARROW=0)
    monkeypatch.setattr(last_lyr, "_run_moe_down_rot", orig_moe)
    c_tap0 = model.make_cache(kv_quant="fp16")
    c_tap1 = model.make_cache(kv_quant="fp16")
    monkeypatch.setenv("COASTLINE_TAIL_NARROW", "0")
    ht0, t0 = model.forward_hidden(ids, cache=c_tap0, last_only=True, capture_taps=True)
    monkeypatch.setenv("COASTLINE_TAIL_NARROW", "1")
    ht1, t1 = model.forward_hidden(ids, cache=c_tap1, last_only=True, capture_taps=True)
    mx.eval(ht0, ht1, t0, t1)
    assert t0 is not None and t1 is not None and t1.shape == (4, t_cur, 2304)
    assert float(mx.max(mx.abs(ht0.astype(mx.float32) - ht1.astype(mx.float32))).item()) == 0.0
    assert float(mx.max(mx.abs(t0.astype(mx.float32) - t1.astype(mx.float32))).item()) == 0.0

    c_all0 = model.make_cache(kv_quant="fp16")
    c_all1 = model.make_cache(kv_quant="fp16")
    monkeypatch.setenv("COASTLINE_TAIL_NARROW", "0")
    ha0, _ = model.forward_hidden(ids, cache=c_all0, last_only=False, capture_taps=False)
    monkeypatch.setenv("COASTLINE_TAIL_NARROW", "1")
    ha1, _ = model.forward_hidden(ids, cache=c_all1, last_only=False, capture_taps=False)
    mx.eval(ha0, ha1)
    assert ha1.shape == (t_cur, 2304)
    assert float(mx.max(mx.abs(ha0.astype(mx.float32) - ha1.astype(mx.float32))).item()) == 0.0


# ==============================================================================
# 3. Fast TQ4 Global KV Kernels (`COASTLINE_TQ4_FAST`)
# ==============================================================================


@pytest.mark.parametrize("seq_len", [64, 256, 300, 1500])
@pytest.mark.parametrize("use_qjl", [False, True])
def test_tq4_fast_decode_parity_and_b1_b6_exactness(seq_len: int, use_qjl: bool, monkeypatch) -> None:
    """Verify fast TQ4 decode (`fast::exp2` + coalesced `ushort` + TK prefetch + 1-pass <=256) vs FP16 & baseline."""
    rng = np.random.default_rng(7000 + seq_len + 31 * int(use_qjl))
    b = 6
    q_start_abs = seq_len - b

    k_fp16 = mx.array((rng.standard_normal((seq_len, 8, 128)) * 0.75).astype(np.float16))
    v_fp16 = mx.array(rng.standard_normal((seq_len, 8, 128)).astype(np.float16))
    q_h = mx.array((rng.standard_normal((b, 24, 128)) * 0.75).astype(np.float32)).astype(mx.bfloat16)
    r_raw = mx.array((rng.standard_normal((b, 24, 16)) * 0.5).astype(np.float32)).astype(mx.bfloat16)
    rel_scale = mx.array((rng.standard_normal((24, 16)) * 0.5).astype(np.float32))
    rel_proj_t = mx.array((rng.standard_normal((1024, 16)) * 0.15).astype(np.float32))
    sinks = mx.array((rng.standard_normal((b, 24)) * 0.5 + 0.5).astype(np.float32))
    g_lin = mx.array(rng.standard_normal((b, 3072)).astype(np.float32)).astype(mx.bfloat16)

    cache = TQ4VisitKVCache(use_qjl=use_qjl)
    cache.append(k_fp16, v_fp16)

    monkeypatch.setenv("COASTLINE_TQ4_FAST", "0")
    out_base = cache.decode_attention(q_h, r_raw, rel_scale, rel_proj_t, sinks, g_lin, q_start_abs=q_start_abs)

    monkeypatch.setenv("COASTLINE_TQ4_FAST", "1")
    out_fast = cache.decode_attention(q_h, r_raw, rel_scale, rel_proj_t, sinks, g_lin, q_start_abs=q_start_abs)
    out_b1 = cache.decode_attention(
        q_h[-1:], r_raw[-1:], rel_scale, rel_proj_t, sinks[-1:], g_lin[-1:], q_start_abs=seq_len - 1
    )

    ref_fp16 = gqa_online_decode_rel(
        q_h, k_fp16, v_fp16, r_raw, rel_scale, rel_proj_t, sinks, g_lin,
        is_ring=False, n_valid=seq_len, oldest=0, q_start_abs=q_start_abs, k_start_abs=0,
    )
    mx.eval(out_base, out_fast, out_b1, ref_fp16)

    assert out_fast.shape == (b, 3072) and out_fast.dtype == mx.bfloat16
    assert np.isfinite(np.asarray(out_fast.astype(mx.float32))).all()

    # Parity vs FP16 reference
    cos_fp16, rel_fp16 = _cos_sim_and_rel_l2(out_fast, ref_fp16)
    assert cos_fp16 > 0.975, f"decode S={seq_len} qjl={use_qjl} cos={cos_fp16:.4f} rel={rel_fp16:.4f}"
    assert rel_fp16 < 0.22, f"decode S={seq_len} qjl={use_qjl} cos={cos_fp16:.4f} rel={rel_fp16:.4f}"

    # Tight parity vs COASTLINE_TQ4_FAST=0 baseline
    cos_bf, _ = _cos_sim_and_rel_l2(out_fast, out_base)
    diff_bf = np.abs(np.asarray(out_fast.astype(mx.float32)) - np.asarray(out_base.astype(mx.float32)))
    assert cos_bf > 0.9999
    assert float(diff_bf.max()) < 2.5e-2
    assert float(diff_bf.mean()) < 2.0e-3

    # Exact 0.0 bit-identity between B=1 and B=6
    assert float(mx.max(mx.abs(out_fast[-1:].astype(mx.float32) - out_b1.astype(mx.float32))).item()) == 0.0


@pytest.mark.parametrize("seq_len", [64, 256, 300, 1500])
@pytest.mark.parametrize("use_qjl", [False, True])
def test_tq4_fast_prefill_parity_and_env_toggle(seq_len: int, use_qjl: bool, monkeypatch) -> None:
    """Verify 1-launch fused fast TQ4 prefill vs FP16 `flash_prefill_gqa_rel_sink` & baseline across S=64..1500."""
    rng = np.random.default_rng(8000 + seq_len + 37 * int(use_qjl))
    t_q = 64 if seq_len <= 256 else 45  # includes non-32-aligned suffix at S=300, 1500
    s_prev = seq_len - t_q

    k_all = mx.array((rng.standard_normal((seq_len, 8, 128)) * 0.75).astype(np.float16))
    v_all = mx.array(rng.standard_normal((seq_len, 8, 128)).astype(np.float16))
    q_h = mx.array((rng.standard_normal((t_q, 24, 128)) * 0.75).astype(np.float32)).astype(mx.bfloat16)
    r_raw = mx.array((rng.standard_normal((t_q, 24, 16)) * 0.5).astype(np.float32)).astype(mx.bfloat16)
    rel_scale = mx.array((rng.standard_normal((24, 16)) * 0.5).astype(np.float32))
    rel_proj_t = mx.array((rng.standard_normal((1024, 16)) * 0.15).astype(np.float32))
    rel_logits = _compute_rel_logits_global(r_raw, rel_scale, rel_proj_t, s_prev)
    sinks = mx.array((rng.standard_normal((t_q, 24)) * 0.5 + 0.5).astype(np.float32))
    g_lin = mx.array(rng.standard_normal((t_q, 3072)).astype(np.float32)).astype(mx.bfloat16)

    cache = TQ4VisitKVCache(use_qjl=use_qjl)
    if s_prev > 0:
        cache.append(k_all[:s_prev], v_all[:s_prev])
    cache.append(k_all[s_prev:], v_all[s_prev:])

    monkeypatch.setenv("COASTLINE_TQ4_FAST", "0")
    out_base = cache.prefill_attention(q_h, rel_logits, sinks, q_start_abs=s_prev, rel_extent=1024)

    monkeypatch.setenv("COASTLINE_TQ4_FAST", "1")
    out_fast = cache.prefill_attention(q_h, rel_logits, sinks, q_start_abs=s_prev, rel_extent=1024)

    ref_fp16 = flash_prefill_gqa_rel_sink(
        q_h, k_all, v_all, rel_logits, sinks, s_prev, 0, False, 0, 1024
    )
    # Cross-check fused prefill + gate vs fast decode on last 6 tokens
    pf_gated6 = (out_fast[-6:].astype(mx.float32) * mx.sigmoid(g_lin[-6:].astype(mx.float32))).astype(mx.bfloat16)
    dec6 = cache.decode_attention(
        q_h[-6:], r_raw[-6:], rel_scale, rel_proj_t, sinks[-6:], g_lin[-6:], q_start_abs=seq_len - 6
    )
    mx.eval(out_base, out_fast, ref_fp16, pf_gated6, dec6)

    assert out_fast.shape == (t_q, 3072) and out_fast.dtype == mx.bfloat16
    assert np.isfinite(np.asarray(out_fast.astype(mx.float32))).all()

    # Parity vs FP16 Flash Prefill
    cos_fp16, rel_fp16 = _cos_sim_and_rel_l2(out_fast, ref_fp16)
    assert cos_fp16 > 0.975, f"prefill S={seq_len} qjl={use_qjl} cos={cos_fp16:.4f} rel={rel_fp16:.4f}"
    assert rel_fp16 < 0.22, f"prefill S={seq_len} qjl={use_qjl} cos={cos_fp16:.4f} rel={rel_fp16:.4f}"

    # Tight parity vs 3-launch COASTLINE_TQ4_FAST=0 baseline
    cos_bf, _ = _cos_sim_and_rel_l2(out_fast, out_base)
    diff_bf = np.abs(np.asarray(out_fast.astype(mx.float32)) - np.asarray(out_base.astype(mx.float32)))
    assert cos_bf > 0.9998
    assert float(diff_bf.max()) < 3.0e-2
    assert float(diff_bf.mean()) < 3.0e-3

    # Prefill vs decode consistency
    diff_pd = np.abs(np.asarray(pf_gated6.astype(mx.float32)) - np.asarray(dec6.astype(mx.float32)))
    assert float(diff_pd.max()) < 3.0e-2
    assert float(diff_pd.mean()) < 3.0e-3


def test_tq4_fast_single_pass_256_dispatch_and_boundary_exactness(monkeypatch) -> None:
    """Verify <=256 uses 1-pass decode (0 Pass-2 combine launches), >256 uses Split-K, and B=1==B=6 across 256."""
    rng = np.random.default_rng(9091)
    seq_len = 260
    k_fp16 = mx.array((rng.standard_normal((seq_len, 8, 128)) * 0.75).astype(np.float16))
    v_fp16 = mx.array(rng.standard_normal((seq_len, 8, 128)).astype(np.float16))
    q_h = mx.array((rng.standard_normal((6, 24, 128)) * 0.75).astype(np.float32)).astype(mx.bfloat16)
    r_raw = mx.array((rng.standard_normal((6, 24, 16)) * 0.5).astype(np.float32)).astype(mx.bfloat16)
    rel_scale = mx.array((rng.standard_normal((24, 16)) * 0.5).astype(np.float32))
    rel_proj_t = mx.array((rng.standard_normal((1024, 16)) * 0.15).astype(np.float32))
    sinks = mx.array((rng.standard_normal((6, 24)) * 0.5 + 0.5).astype(np.float32))
    g_lin = mx.array(rng.standard_normal((6, 3072)).astype(np.float32)).astype(mx.bfloat16)

    cache = TQ4VisitKVCache(use_qjl=False)
    cache.append(k_fp16, v_fp16)

    monkeypatch.setenv("COASTLINE_TQ4_FAST", "1")
    with mock.patch(
        "coastline_mlx.inkling2.kv_tq4._get_tq4_decode_splitk_combine_kernel",
        wraps=tq4_inkling_decode.__globals__["_get_tq4_decode_splitk_combine_kernel"],
    ) as spy_comb:
        # S = 64 and S = 256 -> strictly single-pass (0 Pass-2 combine calls!)
        o64 = tq4_inkling_decode(
            q_h[:1], cache.k_codes, cache.k_scales, cache.v_codes, cache.v_scales,
            r_raw[:1], rel_scale, rel_proj_t, sinks[:1], g_lin[:1],
            n_valid=64, q_start_abs=63,
        )
        o256 = tq4_inkling_decode(
            q_h[:1], cache.k_codes, cache.k_scales, cache.v_codes, cache.v_scales,
            r_raw[:1], rel_scale, rel_proj_t, sinks[:1], g_lin[:1],
            n_valid=256, q_start_abs=255,
        )
        assert spy_comb.call_count == 0

        # S = 260 (B = 6 starting at 254 -> rows 0..1 have <=256 visible keys, rows 2..5 have >256)
        o260_b6 = cache.decode_attention(q_h, r_raw, rel_scale, rel_proj_t, sinks, g_lin, q_start_abs=254)
        assert spy_comb.call_count == 1

    # Row j=0 (255 keys) and j=1 (256 keys) run 1-pass as B=1, yet match 2-pass B=6 to 0.0 bit-exact!
    for j in range(6):
        o1 = cache.decode_attention(
            q_h[j : j + 1], r_raw[j : j + 1], rel_scale, rel_proj_t,
            sinks[j : j + 1], g_lin[j : j + 1], q_start_abs=254 + j,
        )
        mx.eval(o1, o260_b6, o64, o256)
        assert float(mx.max(mx.abs(o260_b6[j : j + 1].astype(mx.float32) - o1.astype(mx.float32))).item()) == 0.0

    # Fail-closed invalid env flag
    monkeypatch.setenv("COASTLINE_TQ4_FAST", "maybe")
    with pytest.raises(ValueError, match="COASTLINE_TQ4_FAST"):
        tq4_inkling_prefill(
            q_h[:1], cache.k_codes, cache.k_scales, cache.v_codes, cache.v_scales,
            mx.zeros((1, 24, 1024), dtype=mx.float32), sinks[:1], n_valid=1, q_start_abs=0,
        )
