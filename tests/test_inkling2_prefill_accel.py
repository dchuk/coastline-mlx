"""Standalone unit & numerical parity tests for Inkling-2-Mini prefill acceleration features:

1. Fused 3.00 bpw uint4 AoSoA-32 `simdgroup_matrix<half>` dense prefill MMA
   (`aosoa_u4_dense_mma_prefill`, `COASTLINE_INKLING_FUSED_PREFILL_MMA`).
2. Fused grouped variable-rate (0.75-3.00 bpw) AoSoA-32 MoE prefill MMA
   (`var_moe_prefill_mma`, `build_moe_csr_offsets_gpu`, `COASTLINE_INKLING_FUSED_MOE_MMA`).
3. Scoped looped-layer dense FP16 weight cache (`COASTLINE_INKLING_LOOP_CACHE`:
   parity vs uncached, unpack-count reduction, RAM pressure gating, and leak-free cleanup even on exception).
4. Opt-in prefill-only MoE top-K reduction (`COASTLINE_PREFILL_MOE_TOPK=6` and `4`:
   shapes, finiteness, exact top-8 routing weight-mass preservation, decode `T<=7` untouched,
   and `mlp_tail_only > 0` exact top-8 last-token preservation).
5. Opt-in block-sparse global prefill attention (`COASTLINE_INKLING_SPARSE_GLOBAL_PREFILL`:
   `kv_len <= budget` exact fast path, `kv_len=3072` / `budget=1536` sink + local 1024-band
   `rel_logits` + middle-block needle retrieval + strict causal invariance + FP16 & TQ4 KV cache paths).
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple
from unittest import mock

import mlx.core as mx
import numpy as np
import pytest

from coastline_mlx.inkling2.aosoa import (
    aosoa_u4_dense_gemv,
    aosoa_u4_unpack_dense_f16,
    aosoa_unpack_moe_selected,
    repack_dense_300_u4,
    repack_moe_arena_aosoa32,
)
from coastline_mlx.inkling2.basis import unitary_small_mx
from coastline_mlx.inkling2.fused import (
    flash_prefill_gqa_rel_sink,
    fused_top8_inv2304,
    resolve_inkling_sparse_global_prefill_budget,
    sparse_global_prefill_gqa_rel_sink,
)
from coastline_mlx.inkling2.gemv import (
    BYTES_PER_BLOCK,
    FILE_CODE_TO_RATE_ID,
    build_expert_arena_index,
)
from coastline_mlx.inkling2.model import (
    CoastlineInkling2Cache,
    CoastlineInkling2Config,
    CoastlineInkling2Layer,
    CoastlineInkling2Model,
    CoastlineVariableLinear,
    CoastlineVariableMoEProj,
    inkling_moe_count_sort,
    resolve_inkling_loop_cache_mode,
    resolve_prefill_moe_topk,
)
from coastline_mlx.inkling2.prefill_mma import (
    aosoa_u4_dense_mma_prefill,
    build_moe_csr_offsets_gpu,
    var_moe_prefill_mma,
)


def _cos_sim_and_rel_l2(a: mx.array, b: mx.array) -> Tuple[float, float]:
    af = np.asarray(a.astype(mx.float32), dtype=np.float64).reshape(-1)
    bf = np.asarray(b.astype(mx.float32), dtype=np.float64).reshape(-1)
    na = float(np.linalg.norm(af))
    nb = float(np.linalg.norm(bf))
    assert na > 0.0 and nb > 0.0
    cos = float(np.dot(af, bf) / (na * nb))
    rel = float(np.linalg.norm(af - bf) / nb)
    return cos, rel


def _make_dense_u4_weights(rng: np.random.Generator, m: int, n: int) -> Tuple[mx.array, mx.array, mx.array]:
    n_bytes = (m // 16) * (n // 16) * 96
    raw = mx.array(rng.integers(0, 256, size=(n_bytes,), dtype=np.uint8))
    packed = repack_dense_300_u4(raw, m, n)
    lut = mx.array((rng.standard_normal(4096) * 0.15).astype(np.float16))
    row_alpha = mx.array(rng.uniform(0.4, 1.4, size=(m,)).astype(np.float16))
    mx.eval(packed, lut, row_alpha)
    return packed, lut, row_alpha


def _make_var_moe_arena(
    rng: np.random.Generator,
    n_experts: int,
    m: int,
    n: int,
    rate_ids: List[int],
    *,
    with_pass_alpha: bool = False,
) -> Tuple[mx.array, mx.array, mx.array, mx.array, mx.array, mx.array, Optional[mx.array]]:
    assert len(rate_ids) == n_experts
    n_blocks = (m // 16) * (n // 16)
    chunks, offs, cids = [], [], []
    cur = 0
    for e, rid in enumerate(rate_ids):
        bpb = BYTES_PER_BLOCK[rid]
        arr = rng.integers(0, 256, size=(n_blocks * bpb,), dtype=np.uint8)
        chunks.append(arr)
        offs.append(cur)
        cur += arr.size
        cids.append(e % 16)
    raw_arena = mx.array(np.concatenate(chunks), dtype=mx.uint8)
    offsets_mx = mx.array(offs, dtype=mx.uint32)
    rates_mx = mx.array(rate_ids, dtype=mx.uint8)
    cids_mx = mx.array(cids, dtype=mx.uint8)
    luts_mx = mx.array((rng.standard_normal((16, 4096)) * 0.15).astype(np.float16))
    row_alpha_mx = mx.array(rng.uniform(0.4, 1.4, size=(n_experts, m)).astype(np.float16))
    arena_mx = repack_moe_arena_aosoa32(raw_arena, offsets_mx, rates_mx, m, n)
    pass_alpha_mx = (
        mx.array(rng.uniform(0.7, 1.3, size=(n_experts, m)).astype(np.float16))
        if with_pass_alpha
        else None
    )
    arrs = [arena_mx, offsets_mx, rates_mx, cids_mx, luts_mx, row_alpha_mx]
    if pass_alpha_mx is not None:
        arrs.append(pass_alpha_mx)
    mx.eval(*arrs)
    return arena_mx, offsets_mx, rates_mx, cids_mx, luts_mx, row_alpha_mx, pass_alpha_mx


def _build_synthetic_layer(
    lid: int,
    cfg: CoastlineInkling2Config,
    seed: int,
    *,
    mixed_rates: bool = False,
) -> CoastlineInkling2Layer:
    """Build a standalone real `CoastlineInkling2Layer` with compact synthetic weights."""
    rng = np.random.default_rng(seed)
    H, I, Q_DIM, KV_DIM = cfg.hidden_size, cfg.intermediate_size, 3072, 1024
    is_sliding = cfg.is_sliding(lid)
    is_core = cfg.core_start <= lid < cfg.core_end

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

    raw_rates: Dict[str, np.ndarray] = {}
    moe_luts = mx.array((rng.standard_normal((16, 4096)) * 0.05).astype(np.float16))
    for nm, (mo, ni) in (("gate", (I, H)), ("up", (I, H)), ("down", (H, I))):
        if mixed_rates:
            # Cycle across file rate codes covering 0.75..3.00 bpw
            rates_np = (np.arange(cfg.n_routed_experts, dtype=np.uint8) % len(FILE_CODE_TO_RATE_ID)).astype(np.uint8)
        else:
            # File code 5 -> 0.75 bpw (24 B/block) keeps test RAM small
            rates_np = np.full((cfg.n_routed_experts,), 5, dtype=np.uint8)
        raw_rates[nm] = rates_np
        _, _, tot_b = build_expert_arena_index(rates_np, mo, ni)
        tensors[f"moe.{lid}.{nm}.bits"] = mx.array(rng.integers(0, 256, size=(tot_b,), dtype=np.uint8))
        tensors[f"moe.{lid}.{nm}.cid"] = mx.array(np.arange(cfg.n_routed_experts, dtype=np.uint8) % 16)
        tensors[f"moe.{lid}.{nm}.lut"] = moe_luts
        tensors[f"moe.{lid}.{nm}.row_alpha"] = mx.array(
            rng.uniform(0.5, 1.2, size=(cfg.n_routed_experts, mo)).astype(np.float16)
        )
        if is_core:
            tensors[f"moe.{lid}.{nm}.pass_row_alpha"] = mx.array(
                rng.uniform(0.8, 1.2, size=(cfg.num_passes - 1, cfg.n_routed_experts, mo)).astype(np.float16)
            )

    p = f"p.model.layers.{lid}."
    if is_sliding:
        if lid > 0:
            tensors[p + "attention_input.query"] = mx.array((rng.standard_normal((H,)) * 0.1).astype(np.float32))
        tensors[p + "input_layernorm.weight"] = mx.array(
            rng.uniform(0.8, 1.2, size=(H,)).astype(np.float16)
        ).astype(mx.bfloat16)
        for kv_nm in ("k", "v"):
            tensors[p + f"self_attn.{kv_nm}_proj.sconv.conv1d.weight"] = mx.array(
                (rng.standard_normal((KV_DIM, 4)) * 0.2).astype(np.float32)
            )
    else:
        tensors[p + "attention_input.query"] = mx.array((rng.standard_normal((3, H)) * 0.1).astype(np.float32))
        for w_name in ("q_input_layernorm", "k_input_layernorm", "v_input_layernorm"):
            tensors[p + f"{w_name}.weight"] = mx.array(
                rng.uniform(0.8, 1.2, size=(H,)).astype(np.float16)
            ).astype(mx.bfloat16)
        for kv_nm in ("k", "v"):
            tensors[p + f"self_attn.{kv_nm}_proj.sconv.static_weight"] = mx.array(
                (rng.standard_normal((4, KV_DIM)) * 0.2).astype(np.float32)
            )
            tensors[p + f"self_attn.{kv_nm}_proj.sconv.weight_proj.weight"] = mx.array(
                (rng.standard_normal((32, H)) * 0.05).astype(np.float16)
            ).astype(mx.bfloat16)

    tensors[p + "mlp_input.query"] = mx.array((rng.standard_normal((H,)) * 0.1).astype(np.float32))
    tensors[p + "post_attention_layernorm.weight"] = mx.array(
        rng.uniform(0.8, 1.2, size=(H,)).astype(np.float16)
    ).astype(mx.bfloat16)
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

    if is_core:
        for gn in ("q", "k", "v", "mlp"):
            tensors[p + f"{gn}_message_gate.down_proj.weight"] = mx.array(
                (rng.standard_normal((64, 2 * H)) * 0.04).astype(np.float16)
            ).astype(mx.bfloat16)
            tensors[p + f"{gn}_message_gate.forget_gate_proj.weight"] = mx.array(
                (rng.standard_normal((H, 64)) * 0.04).astype(np.float16)
            ).astype(mx.bfloat16)
            tensors[p + f"{gn}_message_gate.message_gate_proj.weight"] = mx.array(
                (rng.standard_normal((H, 64)) * 0.04).astype(np.float16)
            ).astype(mx.bfloat16)

    lyr = CoastlineInkling2Layer(lid, cfg, tensors, raw_rates)
    mx.eval(lyr.arrays())
    return lyr


class _FastMockLayer:
    """Fast deterministic mock layer for non-target visits in 48-visit model tests."""

    def __init__(self, layer_idx: int, cfg: CoastlineInkling2Config, *, fail_on_visit: Optional[int] = None) -> None:
        self.layer_idx = layer_idx
        self.is_block_boundary = (layer_idx % cfg.n_layers_per_attn_res_block) == 0
        self._scale = float(0.985 - 0.001 * (layer_idx % 7))
        self._bias = float(0.004 * ((layer_idx % 5) - 2))
        self._fail_on_visit = fail_on_visit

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
        if self._fail_on_visit is not None and visit_idx == self._fail_on_visit:
            raise RuntimeError(f"injected failure at visit {visit_idx}")
        t = int(hidden.shape[0])
        kv = cache.kv[visit_idx]
        kv.offset += t
        if kv.is_ring:
            kv.ring_ptr = (kv.ring_ptr + t) & (kv.window - 1)
        out = hidden.astype(mx.float32) * self._scale + self._bias
        if messages is not None:
            out = out + messages[:, 0, :].astype(mx.float32) * 0.01
        return out.astype(mx.bfloat16)


def _build_48visit_model_with_real_layers(
    real_layers: Dict[int, CoastlineInkling2Layer],
    cfg: CoastlineInkling2Config,
    seed: int = 5101,
    *,
    fail_on_visit: Optional[int] = None,
) -> CoastlineInkling2Model:
    rng = np.random.default_rng(seed)
    H = cfg.hidden_size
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
    model.layers = [
        real_layers[i] if i in real_layers else _FastMockLayer(i, cfg, fail_on_visit=fail_on_visit)
        for i in range(cfg.num_hidden_layers)
    ]
    embed_tbl = mx.array((rng.standard_normal((256, H)) * 0.25).astype(np.float16)).astype(mx.bfloat16)
    model.embed = lambda ids: embed_tbl[ids.reshape(-1) % 256]  # type: ignore[method-assign]
    mx.eval(embed_tbl, model.final_input_query, model.final_norm_w, model.message_query_flat)
    return model


# ==============================================================================
# 1. Dense 3.00 bpw uint4 AoSoA-32 Fused MMA (`aosoa_u4_dense_mma_prefill`)
# ==============================================================================


@pytest.mark.parametrize("shape", [(3072, 2304), (1024, 2304), (2304, 3072)])
@pytest.mark.parametrize("b_len", [8, 17, 64, 129])
def test_aosoa_u4_dense_mma_prefill_parity(shape: Tuple[int, int], b_len: int) -> None:
    """Verify `aosoa_u4_dense_mma_prefill` parity vs `aosoa_u4_unpack_dense_f16 + matmul` on Inkling shapes."""
    m, n = shape
    rng = np.random.default_rng(10000 + m * 3 + n + b_len)
    packed, lut, row_alpha = _make_dense_u4_weights(rng, m, n)
    x = mx.array((rng.standard_normal((b_len, n)) * 0.25).astype(np.float32))

    w_ref = aosoa_u4_unpack_dense_f16(packed, lut, row_alpha, m, n)
    y_ref = mx.matmul(x.astype(mx.float16), w_ref.T).astype(mx.float32)
    y_mma = aosoa_u4_dense_mma_prefill(x, packed, lut, row_alpha, m, n)
    mx.eval(y_ref, y_mma)

    assert y_mma.shape == (b_len, m)
    assert y_mma.dtype == mx.float32
    assert bool(mx.all(mx.isfinite(y_mma)).item())
    cos, rel = _cos_sim_and_rel_l2(y_mma, y_ref)
    max_abs = float(mx.max(mx.abs(y_mma - y_ref)).item())
    assert cos > 0.99995, f"Low cosine similarity {cos} for shape={shape}, B={b_len}"
    assert rel < 5e-3, f"High rel L2 {rel} for shape={shape}, B={b_len}"
    assert max_abs < 5e-2, f"High max abs diff {max_abs} for shape={shape}, B={b_len}"


def test_aosoa_u4_dense_mma_non_multiple_of_64_and_env_dispatch(monkeypatch) -> None:
    """Verify non-64-aligned M (barrier safety), empty batch, and `COASTLINE_INKLING_FUSED_PREFILL_MMA` toggle."""
    rng = np.random.default_rng(10999)
    # m=48 (3 M-tiles, < 4 SGs/TG) tests partial-TG m_tile_valid barrier safety
    m, n, b_len = 48, 256, 19
    packed, lut, row_alpha = _make_dense_u4_weights(rng, m, n)
    x = mx.array((rng.standard_normal((b_len, n)) * 0.3).astype(np.float32))

    monkeypatch.setenv("COASTLINE_INKLING_FUSED_PREFILL_MMA", "0")
    y_base = aosoa_u4_dense_gemv(x, packed, lut, row_alpha, m, n)
    monkeypatch.setenv("COASTLINE_INKLING_FUSED_PREFILL_MMA", "1")
    y_fused = aosoa_u4_dense_gemv(x, packed, lut, row_alpha, m, n)
    # Decode B=4 must stay on GEMV path (0.0 exact vs flag=0)
    x_dec = x[:4]
    y_dec_1 = aosoa_u4_dense_gemv(x_dec, packed, lut, row_alpha, m, n)
    monkeypatch.setenv("COASTLINE_INKLING_FUSED_PREFILL_MMA", "0")
    y_dec_0 = aosoa_u4_dense_gemv(x_dec, packed, lut, row_alpha, m, n)
    # Empty batch edge case
    y_empty = aosoa_u4_dense_mma_prefill(mx.zeros((0, n), dtype=mx.float32), packed, lut, row_alpha, m, n)
    mx.eval(y_base, y_fused, y_dec_1, y_dec_0, y_empty)

    assert y_empty.shape == (0, m) and y_empty.dtype == mx.float32
    cos, rel = _cos_sim_and_rel_l2(y_fused, y_base)
    assert cos > 0.99995 and rel < 5e-3
    assert float(mx.max(mx.abs(y_dec_1 - y_dec_0)).item()) == 0.0


# ==============================================================================
# 2. Variable-Rate AoSoA-32 Grouped MoE Fused MMA (`var_moe_prefill_mma`)
# ==============================================================================


@pytest.mark.parametrize(
    "shape,with_pass_alpha",
    [
        ((256, 512), False),     # SB16 (K % 256 == 0)
        ((1152, 2304), True),    # Real Inkling gate/up shape + pass_alpha
        ((256, 384), False),     # SB8 (K % 128 == 0, K % 256 != 0)
        ((2304, 1152), True),    # Real Inkling down shape + pass_alpha
        ((48, 256), False),      # Non-multiple-of-64 M (partial TG barrier safety)
    ],
)
def test_var_moe_prefill_mma_parity_all_rates_and_uneven_counts(
    shape: Tuple[int, int],
    with_pass_alpha: bool,
) -> None:
    """Verify `var_moe_prefill_mma` parity vs `aosoa_unpack_moe_selected + gather_mm` across all 9 bitrates."""
    m, n = shape
    rng = np.random.default_rng(20000 + m + n + int(with_pass_alpha))
    n_experts = 18  # 2 experts for every rate 0..8 (0.75..3.00 bpw)
    rate_ids = [e % 9 for e in range(n_experts)]

    arena, offsets, rates, cids, luts, row_alpha, pass_alpha = _make_var_moe_arena(
        rng, n_experts, m, n, rate_ids, with_pass_alpha=with_pass_alpha
    )

    # Uneven token counts: includes 0-token (inactive), 1, 3, 7, 17, 32, 64, and 137 (> 2*TILE_B) slices!
    counts_per_exp = [0, 1, 17, 0, 64, 3, 137, 0, 32, 7, 25, 0, 9, 48, 12, 0, 73, 5]
    assert len(counts_per_exp) == n_experts
    sorted_e_list: List[int] = []
    for e, cnt in enumerate(counts_per_exp):
        sorted_e_list.extend([e] * cnt)
    sorted_e_np = np.array(sorted_e_list, dtype=np.uint32)
    n_slots = int(sorted_e_np.size)

    sorted_e = mx.array(sorted_e_np, dtype=mx.uint32)
    expert_offsets = build_moe_csr_offsets_gpu(sorted_e, n_experts=n_experts)
    ref_offs_np = np.zeros(n_experts + 1, dtype=np.uint32)
    np.cumsum(np.array(counts_per_exp, dtype=np.uint32), out=ref_offs_np[1:])
    mx.eval(expert_offsets)
    assert np.array_equal(np.asarray(expert_offsets), ref_offs_np)

    active_experts = mx.arange(n_experts, dtype=mx.uint32)
    x_sorted = mx.array((rng.standard_normal((n_slots, n)) * 0.25).astype(np.float16))

    w_all = aosoa_unpack_moe_selected(
        arena, offsets, rates, cids, luts, row_alpha, active_experts, m, n, pass_alpha=pass_alpha
    )
    y_ref = mx.gather_mm(
        x_sorted[:, None, :], w_all.swapaxes(-1, -2), rhs_indices=sorted_e, sorted_indices=True
    )[:, 0, :].astype(mx.float32)
    y_mma = var_moe_prefill_mma(
        x_sorted,
        expert_offsets,
        active_experts,
        arena,
        offsets,
        rates,
        cids,
        luts,
        row_alpha,
        pass_alpha=pass_alpha,
    )
    mx.eval(y_ref, y_mma)

    assert y_mma.shape == (n_slots, m)
    assert y_mma.dtype == mx.float32
    assert bool(mx.all(mx.isfinite(y_mma)).item())
    cos, rel = _cos_sim_and_rel_l2(y_mma, y_ref)
    assert cos > 0.99995, f"Low cosine {cos} for shape={shape}, pa={with_pass_alpha}"
    assert rel < 5e-3, f"High rel L2 {rel} for shape={shape}, pa={with_pass_alpha}"


def test_var_moe_prefill_mma_layer_integration(monkeypatch) -> None:
    """Verify `CoastlineInkling2Layer._run_moe_down_rot` parity between `COASTLINE_INKLING_FUSED_MOE_MMA=1` and `0`."""
    rng = np.random.default_rng(20999)
    cfg = CoastlineInkling2Config()
    lyr = _build_synthetic_layer(6, cfg, seed=21001, mixed_rates=True)

    t_len = 24
    m_raw = mx.array((rng.standard_normal((t_len, 2304)) * 0.2).astype(np.float16)).astype(mx.bfloat16)
    m_mix = mx.array((rng.standard_normal((t_len, 2304)) * 0.2).astype(np.float32))

    monkeypatch.setenv("COASTLINE_PREFILL_MOE_TOPK", "0")
    monkeypatch.setenv("COASTLINE_INKLING_G13_PREFILL", "0")
    monkeypatch.setenv("COASTLINE_INKLING_FUSED_MOE_MMA", "0")
    dn_ref, rw_ref = lyr._run_moe_down_rot(m_raw, m_mix, pass_id=1)

    monkeypatch.setenv("COASTLINE_INKLING_FUSED_MOE_MMA", "1")
    dn_mma, rw_mma = lyr._run_moe_down_rot(m_raw, m_mix, pass_id=1)
    mx.eval(dn_ref, rw_ref, dn_mma, rw_mma)

    assert dn_mma.shape == (t_len, 8, 2304)
    assert float(mx.max(mx.abs(rw_mma - rw_ref)).item()) == 0.0
    cos, rel = _cos_sim_and_rel_l2(dn_mma, dn_ref)
    assert cos > 0.9999 and rel < 1e-2


# ==============================================================================
# 3. Inkling Looped-Layer Dense Weight Cache (`COASTLINE_INKLING_LOOP_CACHE`)
# ==============================================================================


def test_inkling_loop_cache_parity_reuse_and_cleanup(monkeypatch) -> None:
    """Verify `COASTLINE_INKLING_LOOP_CACHE` is bit-exact, unpacks core layers 1x across 3 passes, and always clears."""
    monkeypatch.setattr("coastline_mlx.inkling2.model._phys_mem_gib", lambda: 32.0)
    monkeypatch.setattr("coastline_mlx.inkling2.model._active_mem_gb", lambda: 6.0)
    monkeypatch.delenv("COASTLINE_INKLING_MAX_RAM_GB", raising=False)
    monkeypatch.setenv("COASTLINE_INKLING_FUSED_PREFILL_MMA", "0")
    monkeypatch.setenv("COASTLINE_INKLING_FUSED_MOE_MMA", "0")
    monkeypatch.setenv("COASTLINE_PREFILL_MOE_TOPK", "0")
    monkeypatch.setenv("COASTLINE_INKLING_SPARSE_GLOBAL_PREFILL", "0")

    cfg = CoastlineInkling2Config()
    core_lyr = _build_synthetic_layer(6, cfg, seed=30001)  # Core layer visited 3x (visits 6, 18, 30)
    model = _build_48visit_model_with_real_layers({6: core_lyr}, cfg, seed=30002)

    ids = mx.arange(16, dtype=mx.int32)

    # Baseline (uncached)
    monkeypatch.setenv("COASTLINE_INKLING_LOOP_CACHE", "0")
    assert resolve_inkling_loop_cache_mode() == "off"
    c0 = model.make_cache(kv_quant="fp16")
    h_base, _ = model.forward_hidden(ids, c0, last_only=False)
    mx.eval(h_base)

    # Cached ("core") + count unpack_f16 calls on core_lyr
    unpack_calls = 0
    orig_unpack = CoastlineVariableLinear.unpack_f16

    def _counting_unpack(self_lin: CoastlineVariableLinear) -> mx.array:
        nonlocal unpack_calls
        unpack_calls += 1
        return orig_unpack(self_lin)

    monkeypatch.setenv("COASTLINE_INKLING_LOOP_CACHE", "core")
    assert resolve_inkling_loop_cache_mode() == "core"
    c1 = model.make_cache(kv_quant="fp16")
    with mock.patch.object(CoastlineVariableLinear, "unpack_f16", _counting_unpack):
        h_cached, _ = model.forward_hidden(ids, c1, last_only=False)
    mx.eval(h_cached)

    # Core layer has 5 dense projections (q, g, k, v, o), visited 3 times -> must unpack ONLY 5 times total!
    assert unpack_calls == 5, f"Expected 5 dense unpacks across 3 core passes, got {unpack_calls}"
    assert core_lyr._prefill_dense_cache is None, "Cached FP16 dense weights must be cleared after forward_hidden"
    assert float(mx.max(mx.abs(h_base - h_cached)).item()) == 0.0

    # Low-memory pressure must skip dense cache completely
    monkeypatch.setattr("coastline_mlx.inkling2.model._phys_mem_gib", lambda: 16.0)
    unpack_calls = 0
    c_low = model.make_cache(kv_quant="fp16")
    with mock.patch.object(CoastlineVariableLinear, "unpack_f16", _counting_unpack):
        h_low, _ = model.forward_hidden(ids, c_low, last_only=False)
    mx.eval(h_low)
    assert unpack_calls == 0
    assert core_lyr._prefill_dense_cache is None
    assert float(mx.max(mx.abs(h_base - h_low)).item()) == 0.0

    # Cleanup even on exception mid-forward (after core_lyr populated all 5 cached weights on visit 6!)
    monkeypatch.setattr("coastline_mlx.inkling2.model._phys_mem_gib", lambda: 32.0)
    model_fail = _build_48visit_model_with_real_layers({6: core_lyr}, cfg, seed=30002, fail_on_visit=7)
    captured_dicts: List[Dict[str, mx.array]] = []
    captured_sizes: List[int] = []
    orig_call = CoastlineInkling2Layer.__call__

    def _spy_call(self_lyr: CoastlineInkling2Layer, *args, **kwargs):
        out = orig_call(self_lyr, *args, **kwargs)
        if self_lyr._prefill_dense_cache is not None:
            captured_dicts.append(self_lyr._prefill_dense_cache)
            captured_sizes.append(len(self_lyr._prefill_dense_cache))
        return out

    c_err = model_fail.make_cache(kv_quant="fp16")
    with mock.patch.object(CoastlineInkling2Layer, "__call__", _spy_call):
        with pytest.raises(RuntimeError, match="injected failure at visit 7"):
            model_fail.forward_hidden(ids, c_err, last_only=False)

    assert len(captured_dicts) == 1
    assert captured_sizes == [5], f"Expected all 5 dense weights cached before exception, got {captured_sizes}"
    assert len(captured_dicts[0]) == 0, "Cache dict contents must be cleared on exception"
    assert core_lyr._prefill_dense_cache is None, "Layer cache reference must be reset to None on exception"

    # Fail-closed validation
    monkeypatch.setenv("COASTLINE_INKLING_LOOP_CACHE", "invalid_mode")
    with pytest.raises(ValueError, match="COASTLINE_INKLING_LOOP_CACHE"):
        resolve_inkling_loop_cache_mode()


# ==============================================================================
# 4. Opt-In Prefill-Only MoE Top-K Reduction (`COASTLINE_PREFILL_MOE_TOPK`)
# ==============================================================================


@pytest.mark.parametrize("topk", [6, 4])
def test_prefill_moe_topk_mass_preservation_and_paths(monkeypatch, topk: int) -> None:
    """Verify `COASTLINE_PREFILL_MOE_TOPK=6` and `4` across fallback, sgmm, fused MMA, and zero-sync GPU paths."""
    rng = np.random.default_rng(40000 + topk)
    cfg = CoastlineInkling2Config()
    lyr = _build_synthetic_layer(23, cfg, seed=40010)

    # Exact top-8 reference at T=16
    m_raw_16 = mx.array((rng.standard_normal((16, 2304)) * 0.2).astype(np.float16)).astype(mx.bfloat16)
    m_mix_16 = mx.array((rng.standard_normal((16, 2304)) * 0.2).astype(np.float32))
    monkeypatch.setenv("COASTLINE_INKLING_FUSED_MOE_MMA", "0")
    monkeypatch.setenv("COASTLINE_INKLING_G13_PREFILL", "0")
    monkeypatch.setenv("COASTLINE_PREFILL_MOE_TOPK", "0")
    assert resolve_prefill_moe_topk() == 0
    dn_ref16, rw_ref16 = lyr._run_moe_down_rot(m_raw_16, m_mix_16, pass_id=0)
    mx.eval(dn_ref16, rw_ref16)

    monkeypatch.setenv("COASTLINE_PREFILL_MOE_TOPK", str(topk))
    assert resolve_prefill_moe_topk() == topk

    # (a) Fallback chunked gather_mm path (G13_PREFILL=0, FUSED_MOE_MMA=0)
    dn_fb, rw_fb = lyr._run_moe_down_rot(m_raw_16, m_mix_16, pass_id=0)
    out_fb = fused_top8_inv2304(dn_fb, rw_fb, lyr.moe_out_signs)

    # (b) Direct sgmm path (T=16 <= 44, G13_PREFILL=1)
    monkeypatch.setenv("COASTLINE_INKLING_G13_PREFILL", "1")
    dn_sg, rw_sg = lyr._run_moe_down_rot(m_raw_16, m_mix_16, pass_id=0)
    out_sg = fused_top8_inv2304(dn_sg, rw_sg, lyr.moe_out_signs)

    # (c) Fused grouped MoE MMA path (FUSED_MOE_MMA=1)
    monkeypatch.setenv("COASTLINE_INKLING_FUSED_MOE_MMA", "1")
    dn_mma, rw_mma = lyr._run_moe_down_rot(m_raw_16, m_mix_16, pass_id=0)
    out_mma = fused_top8_inv2304(dn_mma, rw_mma, lyr.moe_out_signs)
    mx.eval(dn_fb, rw_fb, out_fb, dn_sg, rw_sg, out_sg, dn_mma, rw_mma, out_mma)

    for dn_k, rw_k, out_k in ((dn_fb, rw_fb, out_fb), (dn_sg, rw_sg, out_sg), (dn_mma, rw_mma, out_mma)):
        assert dn_k.shape == (16, topk, 2304)
        assert rw_k.shape == (16, topk)
        assert out_k.shape == (16, 2304) and out_k.dtype == mx.bfloat16
        assert bool(mx.all(mx.isfinite(dn_k)).item())
        assert bool(mx.all(mx.isfinite(rw_k)).item())
        assert bool(mx.all(mx.isfinite(out_k)).item())
        # Exact weight-mass preservation: sum(rw_k) == sum(rw_top8) == 8.0
        mass_ref = mx.sum(rw_ref16, axis=-1)
        mass_k = mx.sum(rw_k, axis=-1)
        assert float(mx.max(mx.abs(mass_k - mass_ref)).item()) < 1e-5
        # Relative weight proportions preserved
        expected_rw_k = rw_ref16[:, :topk] * (
            mx.sum(rw_ref16, axis=-1, keepdims=True) / mx.sum(rw_ref16[:, :topk], axis=-1, keepdims=True)
        )
        assert float(mx.max(mx.abs(rw_k - expected_rw_k)).item()) < 1e-5

    # (d) Zero-sync GPU path (T=384, with COUNT_SORT=1 and COUNT_SORT=0)
    m_raw_384 = mx.array((rng.standard_normal((384, 2304)) * 0.2).astype(np.float16)).astype(mx.bfloat16)
    m_mix_384 = mx.array((rng.standard_normal((384, 2304)) * 0.2).astype(np.float32))
    monkeypatch.setenv("COASTLINE_INKLING_FUSED_MOE_MMA", "0")
    monkeypatch.setenv("COASTLINE_INKLING_G13_PREFILL", "1")
    monkeypatch.setenv("COASTLINE_INKLING_COUNT_SORT", "0")
    dn_384_a, rw_384_a = lyr._run_moe_down_rot(m_raw_384, m_mix_384, pass_id=0)
    monkeypatch.setenv("COASTLINE_INKLING_COUNT_SORT", "1")
    dn_384_cs, rw_384_cs = lyr._run_moe_down_rot(m_raw_384, m_mix_384, pass_id=0)
    mx.eval(dn_384_a, rw_384_a, dn_384_cs, rw_384_cs)
    assert dn_384_a.shape == (384, topk, 2304)
    assert rw_384_a.shape == (384, topk)
    assert float(mx.max(mx.abs(mx.sum(rw_384_a, axis=-1) - 8.0)).item()) < 1e-5
    assert float(mx.max(mx.abs(dn_384_a - dn_384_cs)).item()) == 0.0
    assert float(mx.max(mx.abs(rw_384_a - rw_384_cs)).item()) == 0.0


def test_prefill_moe_topk_decode_and_mlp_tail_untouched(monkeypatch) -> None:
    """Verify decode/verify (`T <= 7`) and `mlp_tail_only > 0` ALWAYS keep exact top-8 even when `PREFILL_MOE_TOPK=4`."""
    rng = np.random.default_rng(40999)
    cfg = CoastlineInkling2Config()
    lyr = _build_synthetic_layer(23, cfg, seed=41001)

    # 1. Decode T=1 and Verify T=4 untouched
    for t_dec in (1, 4):
        m_raw = mx.array((rng.standard_normal((t_dec, 2304)) * 0.2).astype(np.float16)).astype(mx.bfloat16)
        m_mix = mx.array((rng.standard_normal((t_dec, 2304)) * 0.2).astype(np.float32))
        monkeypatch.setenv("COASTLINE_PREFILL_MOE_TOPK", "0")
        dn0, rw0 = lyr._run_moe_down_rot(m_raw, m_mix, pass_id=0)
        monkeypatch.setenv("COASTLINE_PREFILL_MOE_TOPK", "4")
        dn4, rw4 = lyr._run_moe_down_rot(m_raw, m_mix, pass_id=0)
        mx.eval(dn0, rw0, dn4, rw4)
        assert dn4.shape == (t_dec, 8, 2304) and rw4.shape == (t_dec, 8)
        assert float(mx.max(mx.abs(dn0 - dn4)).item()) == 0.0
        assert float(mx.max(mx.abs(rw0 - rw4)).item()) == 0.0

    # 2. mlp_tail_only > 0 preserves exact top-8 on the last token (both tail <= 7 and tail > 7!)
    t_len = 24
    hidden = mx.array((rng.standard_normal((t_len, 2304)) * 0.2).astype(np.float16)).astype(mx.bfloat16)
    blk0 = mx.array((rng.standard_normal((t_len, 2304)) * 0.2).astype(np.float16)).astype(mx.bfloat16)
    monkeypatch.setenv("COASTLINE_INKLING_FUSED_MOE_MMA", "0")
    monkeypatch.setenv("COASTLINE_INKLING_G13_PREFILL", "1")
    for tail_n in (4, 12):
        c0 = CoastlineInkling2Cache(cfg, kv_quant="fp16")
        c4 = CoastlineInkling2Cache(cfg, kv_quant="fp16")
        monkeypatch.setenv("COASTLINE_PREFILL_MOE_TOPK", "0")
        y0 = lyr(hidden, [blk0], c0, visit_idx=47, pass_id=0, mlp_tail_only=tail_n)
        monkeypatch.setenv("COASTLINE_PREFILL_MOE_TOPK", "4")
        y4 = lyr(hidden, [blk0], c4, visit_idx=47, pass_id=0, mlp_tail_only=tail_n)
        mx.eval(y0, y4)
        assert y4.shape == (tail_n, 2304)
        assert float(mx.max(mx.abs(y0[-1:] - y4[-1:])).item()) == 0.0

    # 3. Counting sort with top_k != 8 matches argsort bit-exactly
    flat_e = mx.array(rng.integers(0, 128, size=(384 * 6,), dtype=np.uint32))
    se, ti, inv = inkling_moe_count_sort(flat_e, n_experts=128, top_k=6)
    order = mx.argsort(flat_e)
    mx.eval(se, ti, inv, order)
    assert mx.array_equal(se, flat_e[order].astype(mx.uint32)).item()
    assert mx.array_equal(ti, (order // 6).astype(mx.uint32)).item()
    assert mx.array_equal(inv, mx.argsort(order).astype(mx.uint32)).item()

    # 4. Invalid env value validation
    monkeypatch.setenv("COASTLINE_PREFILL_MOE_TOPK", "9")
    with pytest.raises(ValueError, match="COASTLINE_PREFILL_MOE_TOPK"):
        resolve_prefill_moe_topk()


# ==============================================================================
# 5. Opt-In Block-Sparse Global Prefill (`COASTLINE_INKLING_SPARSE_GLOBAL_PREFILL`)
# ==============================================================================


def test_sparse_global_prefill_exact_fast_path_and_env_parsing(monkeypatch) -> None:
    """Verify `kv_len <= budget` takes the 0.0 bit-exact fast path and env flag parsing is fail-closed."""
    monkeypatch.delenv("COASTLINE_INKLING_SPARSE_GLOBAL_PREFILL", raising=False)
    assert resolve_inkling_sparse_global_prefill_budget() == 0
    monkeypatch.setenv("COASTLINE_INKLING_SPARSE_GLOBAL_PREFILL", "1")
    assert resolve_inkling_sparse_global_prefill_budget() == 2048
    monkeypatch.setenv("COASTLINE_INKLING_SPARSE_GLOBAL_PREFILL", "1536")
    assert resolve_inkling_sparse_global_prefill_budget() == 1536
    monkeypatch.setenv("COASTLINE_INKLING_SPARSE_GLOBAL_PREFILL", "0")
    assert resolve_inkling_sparse_global_prefill_budget() == 0
    monkeypatch.setenv("COASTLINE_INKLING_SPARSE_GLOBAL_PREFILL", "64")
    with pytest.raises(ValueError, match="COASTLINE_INKLING_SPARSE_GLOBAL_PREFILL"):
        resolve_inkling_sparse_global_prefill_budget()

    rng = np.random.default_rng(50001)
    s_len = 1536
    q = mx.array((rng.standard_normal((s_len, 24, 128)) * 0.2).astype(np.float16)).astype(mx.bfloat16)
    k = mx.array((rng.standard_normal((s_len, 8, 128)) * 0.2).astype(np.float16))
    v = mx.array((rng.standard_normal((s_len, 8, 128)) * 0.2).astype(np.float16))
    rel = mx.array((rng.standard_normal((s_len, 24, 1024)) * 0.1).astype(np.float32))
    sinks = mx.array((rng.standard_normal((s_len, 24)) * 0.1).astype(np.float32))

    ref = flash_prefill_gqa_rel_sink(q, k, v, rel, sinks, 0, 0, False, 0, 1024)
    got = sparse_global_prefill_gqa_rel_sink(q, k, v, rel, sinks, 0, 0, 1024, budget=1536)
    mx.eval(ref, got)
    assert float(mx.max(mx.abs(ref - got)).item()) == 0.0


def test_sparse_global_prefill_3072_sinks_relband_needle_and_causality() -> None:
    """Verify `kv_len=3072, budget=1536` preserves sinks, 1024-band rel_logits, middle-block retrieval, & causality."""
    rng = np.random.default_rng(50101)
    s_len = 3072
    budget = 1536
    rel_ext = 1024

    q_np = (rng.standard_normal((s_len, 24, 128)) * 0.15).astype(np.float32)
    k_np = (rng.standard_normal((s_len, 8, 128)) * 0.15).astype(np.float32)
    v_np = (rng.standard_normal((s_len, 8, 128)) * 0.2).astype(np.float32)
    rel_np = (rng.standard_normal((s_len, 24, rel_ext)) * 0.1).astype(np.float32)
    sinks_np = (rng.standard_normal((s_len, 24)) * 0.1).astype(np.float32)

    q = mx.array(q_np).astype(mx.bfloat16)
    k = mx.array(k_np).astype(mx.float16)
    v = mx.array(v_np).astype(mx.float16)
    rel = mx.array(rel_np)
    sinks = mx.array(sinks_np)

    out_exact = flash_prefill_gqa_rel_sink(q, k, v, rel, sinks, 0, 0, False, 0, rel_ext)
    out_sparse = sparse_global_prefill_gqa_rel_sink(q, k, v, rel, sinks, 0, 0, rel_ext, budget=budget)
    mx.eval(out_exact, out_sparse)

    assert out_sparse.shape == (s_len, 3072) and out_sparse.dtype == mx.bfloat16
    assert bool(mx.all(mx.isfinite(out_sparse)).item())
    # Early prefix (n_causal <= budget) MUST match exact attention 0.0 bit-for-bit
    assert float(mx.max(mx.abs(out_sparse[:budget] - out_exact[:budget])).item()) == 0.0

    # 1. Causal invariance under arbitrary future K/V perturbation (even non-64-aligned cut p=2500!)
    k_pert = mx.concatenate([k[:2500], -10.0 * k[2500:] + 5.0], axis=0)
    v_pert = mx.concatenate([v[:2500], -10.0 * v[2500:] - 3.0], axis=0)
    out_kv_pert = sparse_global_prefill_gqa_rel_sink(q, k_pert, v_pert, rel, sinks, 0, 0, rel_ext, budget=budget)
    mx.eval(out_kv_pert)
    assert float(mx.max(mx.abs(out_sparse[:2500] - out_kv_pert[:2500])).item()) == 0.0

    # 2. Causal invariance under full future Q/K/V/rel/sinks perturbation at tile boundary p=2560
    q_pert = mx.concatenate([q[:2560], -q[2560:] * 3.0], axis=0)
    k_pert_2560 = mx.concatenate([k[:2560], -10.0 * k[2560:] + 5.0], axis=0)
    v_pert_2560 = mx.concatenate([v[:2560], -10.0 * v[2560:] - 3.0], axis=0)
    rel_pert = mx.concatenate([rel[:2560], rel[2560:] + 10.0], axis=0)
    sinks_pert = mx.concatenate([sinks[:2560], sinks[2560:] + 20.0], axis=0)
    out_all_pert = sparse_global_prefill_gqa_rel_sink(
        q_pert, k_pert_2560, v_pert_2560, rel_pert, sinks_pert, 0, 0, rel_ext, budget=budget
    )
    mx.eval(out_all_pert)
    assert float(mx.max(mx.abs(out_sparse[:2560] - out_all_pert[:2560])).item()) == 0.0

    # 3. Chunked 3x1024 prefill matches single-pass 3072 bit-for-bit
    chunk_outs = []
    for c0 in (0, 1024, 2048):
        c1 = c0 + 1024
        chunk_outs.append(
            sparse_global_prefill_gqa_rel_sink(
                q[c0:c1], k[:c1], v[:c1], rel[c0:c1], sinks[c0:c1], c0, 0, rel_ext, budget=budget
            )
        )
    out_chunked = mx.concatenate(chunk_outs, axis=0)
    mx.eval(out_chunked)
    assert float(mx.max(mx.abs(out_sparse - out_chunked)).item()) == 0.0

    # 4. Preserves exact local 1024-band `rel_logits` (strong spike at d=700 inside 1024-band)
    rel_band = np.zeros_like(rel_np)
    rel_band[:, :, 700] = 40.0
    rel_band_mx = mx.array(rel_band)
    ex_rel = flash_prefill_gqa_rel_sink(q, k, v, rel_band_mx, sinks, 0, 0, False, 0, rel_ext)
    sp_rel = sparse_global_prefill_gqa_rel_sink(q, k, v, rel_band_mx, sinks, 0, 0, rel_ext, budget=budget)
    mx.eval(ex_rel, sp_rel)
    cos_rel, rel_err = _cos_sim_and_rel_l2(sp_rel[2048:], ex_rel[2048:])
    assert cos_rel > 0.9999 and rel_err < 1e-2

    # 5. Preserves attention sinks [0..64) AND per-query zero-value sink scalar
    # 5a. Strong sink-token key signal in [0..64) retrieved accurately at q >= 2048
    dir_vec = rng.standard_normal((8, 128)).astype(np.float32)
    dir_vec /= np.linalg.norm(dir_vec, axis=-1, keepdims=True)
    k_sink_np = k_np.copy()
    k_sink_np[:64] = dir_vec[None, :, :] * 15.0
    q_sink_np = q_np.copy()
    for h in range(24):
        q_sink_np[2048:, h, :] = dir_vec[h // 3] * 15.0
    ex_sk = flash_prefill_gqa_rel_sink(
        mx.array(q_sink_np).astype(mx.bfloat16), mx.array(k_sink_np).astype(mx.float16), v, rel, sinks, 0, 0, False, 0, rel_ext
    )
    sp_sk = sparse_global_prefill_gqa_rel_sink(
        mx.array(q_sink_np).astype(mx.bfloat16), mx.array(k_sink_np).astype(mx.float16), v, rel, sinks, 0, 0, rel_ext, budget=budget
    )
    mx.eval(ex_sk, sp_sk)
    cos_sk, rel_sk = _cos_sim_and_rel_l2(sp_sk[2048:], ex_sk[2048:])
    assert cos_sk > 0.9999 and rel_sk < 1e-2

    # 5b. Huge per-query zero-value sink scalar drives output to ~0
    sinks_hi = mx.full((s_len, 24), 80.0, dtype=mx.float32)
    sp_zsink = sparse_global_prefill_gqa_rel_sink(q, k, v, rel, sinks_hi, 0, 0, rel_ext, budget=budget)
    mx.eval(sp_zsink)
    assert float(mx.max(mx.abs(sp_zsink.astype(mx.float32))).item()) < 1e-5

    # 6. Coarse middle-block selection retrieves a planted needle in block 10 (tokens 640..703)
    k_needle_np = k_np.copy()
    k_needle_np[640:704] = dir_vec[None, :, :] * 15.0
    ex_nd = flash_prefill_gqa_rel_sink(
        mx.array(q_sink_np).astype(mx.bfloat16), mx.array(k_needle_np).astype(mx.float16), v, rel, sinks, 0, 0, False, 0, rel_ext
    )
    sp_nd = sparse_global_prefill_gqa_rel_sink(
        mx.array(q_sink_np).astype(mx.bfloat16), mx.array(k_needle_np).astype(mx.float16), v, rel, sinks, 0, 0, rel_ext, budget=budget
    )
    mx.eval(ex_nd, sp_nd)
    cos_nd, rel_nd = _cos_sim_and_rel_l2(sp_nd[2048:], ex_nd[2048:])
    assert cos_nd > 0.9999 and rel_nd < 1e-2


@pytest.mark.parametrize("kv_quant", ["fp16", "tq4"])
def test_sparse_global_prefill_layer_integration_fp16_and_tq4(monkeypatch, kv_quant: str) -> None:
    """Verify global `CoastlineInkling2Layer` works cleanly with `COASTLINE_INKLING_SPARSE_GLOBAL_PREFILL` on FP16 & TQ4."""
    rng = np.random.default_rng(50999 + (0 if kv_quant == "fp16" else 1))
    cfg = CoastlineInkling2Config()
    lyr = _build_synthetic_layer(23, cfg, seed=51001)  # L23 is a global visit (is_sliding=False)

    t_len = 320
    hidden = mx.array((rng.standard_normal((t_len, 2304)) * 0.2).astype(np.float16)).astype(mx.bfloat16)
    blk0 = mx.array((rng.standard_normal((t_len, 2304)) * 0.2).astype(np.float16)).astype(mx.bfloat16)

    monkeypatch.setenv("COASTLINE_INKLING_FUSED_MOE_MMA", "0")
    monkeypatch.setenv("COASTLINE_PREFILL_MOE_TOPK", "0")

    # (a) kv_len (320) <= budget (512): exact fast path (0.0 bit-exact vs disabled)
    c_off = CoastlineInkling2Cache(cfg, kv_quant=kv_quant)
    c_fast = CoastlineInkling2Cache(cfg, kv_quant=kv_quant)
    monkeypatch.setenv("COASTLINE_INKLING_SPARSE_GLOBAL_PREFILL", "0")
    y_off = lyr(hidden, [blk0], c_off, visit_idx=47, pass_id=0)
    monkeypatch.setenv("COASTLINE_INKLING_SPARSE_GLOBAL_PREFILL", "512")
    y_fast = lyr(hidden, [blk0], c_fast, visit_idx=47, pass_id=0)
    mx.eval(y_off, y_fast)
    assert float(mx.max(mx.abs(y_off - y_fast)).item()) == 0.0

    # (b) kv_len (320) > budget (192): activates block-sparse global prefill on both FP16 & TQ4 caches
    c_sp = CoastlineInkling2Cache(cfg, kv_quant=kv_quant)
    monkeypatch.setenv("COASTLINE_INKLING_SPARSE_GLOBAL_PREFILL", "192")
    y_sp = lyr(hidden, [blk0], c_sp, visit_idx=47, pass_id=0)
    mx.eval(y_sp)
    assert y_sp.shape == (t_len, 2304) and y_sp.dtype == mx.bfloat16
    assert bool(mx.all(mx.isfinite(y_sp)).item())
    assert c_sp.kv[47].offset == t_len
