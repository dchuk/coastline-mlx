"""Comprehensive unit & bit-exact parity tests for the Astra Inkling-2-Mini prefill & 7.2 GB RAM-cap pack:

1. Amortized 16-superblock LUT MoE unpacker (`COASTLINE_INKLING_UNPACK_SB`) + output-row panels
   (`var_moe_unpack_panel_f16`, `var_moe_unpack_gate_up_panel_f16`, `COASTLINE_INKLING_MOE_PANELS`).
2. 2-state streamed pass messages (`COASTLINE_INKLING_STREAM_MSGS`, 453 MB -> 57 MB) + default
   `COASTLINE_INKLING_LOOP_CACHE="off"` policy.
3. FP16-input/FP16-output `fused_inv1152_swiglu_fwd1152` and FP16-input indirect-`inv_order`
   `fused_topk_inv2304`.
4. Virtual-append multi-query local ring attention (`gqa_online_verify_ring_virtual_rel`,
   `COASTLINE_INKLING_VIRTUAL_RING_ATTN`), alias-safe functional `VisitKVCache.append()`,
   and untouched-ring verify/commit lifecycle.
5. 2D `(channel, time_tile=64)` parallel static/dynamic short-convs and coalesced transposed
   `[2304, 128]` prefill router with deterministic parallel lowest-index tie-breaking.
6. Strictly causal non-tile-aligned query selection & non-truncating minimum budget in
   `sparse_global_prefill_gqa_rel_sink`.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import mlx.core as mx
import numpy as np
import pytest

from coastline_mlx.inkling2.aosoa import (
    aosoa_unpack_moe_selected,
    repack_moe_arena_aosoa32,
    resolve_inkling_unpack_sb,
    var_moe_unpack_gate_up_panel_f16,
    var_moe_unpack_panel_f16,
)
from coastline_mlx.inkling2.fused import (
    dynamic_short_conv,
    flash_prefill_gqa_rel_sink,
    fused_inv1152_swiglu_fwd1152,
    fused_sigmoid_topk8_router,
    fused_top8_inv2304,
    fused_topk_inv2304,
    gqa_online_decode_rel,
    gqa_online_verify_ring_virtual_rel,
    resolve_inkling_sparse_global_prefill_budget,
    sparse_global_prefill_gqa_rel_sink,
    static_short_conv,
)
from coastline_mlx.inkling2.gemv import (
    BYTES_PER_BLOCK,
    build_expert_arena_index,
)
from coastline_mlx.inkling2.model import (
    CoastlineInkling2Cache,
    CoastlineInkling2Config,
    CoastlineInkling2Layer,
    CoastlineInkling2Model,
    CoastlineVariableMoEProj,
    VisitKVCache,
    resolve_inkling_kv_quant,
    resolve_inkling_loop_cache_mode,
    resolve_inkling_moe_panels,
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


def _build_synthetic_local_layer(
    lid: int,
    cfg: CoastlineInkling2Config,
    seed: int,
) -> CoastlineInkling2Layer:
    """Build a compact synthetic real `CoastlineInkling2Layer` (sliding local ring) for verify tests."""
    rng = np.random.default_rng(seed)
    H, I, Q_DIM, KV_DIM = cfg.hidden_size, cfg.intermediate_size, 3072, 1024
    assert cfg.is_sliding(lid)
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
        rates_np = np.full((cfg.n_routed_experts,), 5, dtype=np.uint8)  # 0.75 bpw keeps test RAM small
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
    if lid > 0:
        tensors[p + "attention_input.query"] = mx.array((rng.standard_normal((H,)) * 0.1).astype(np.float32))
    tensors[p + "input_layernorm.weight"] = mx.array(
        rng.uniform(0.8, 1.2, size=(H,)).astype(np.float16)
    ).astype(mx.bfloat16)
    for kv_nm in ("k", "v"):
        tensors[p + f"self_attn.{kv_nm}_proj.sconv.conv1d.weight"] = mx.array(
            (rng.standard_normal((KV_DIM, 4)) * 0.2).astype(np.float32)
        )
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


# ==============================================================================
# 1. Amortized 16-SB LUT Unpack & Panelized Gate+Up / Down FP16 MoE
# ==============================================================================


def test_env_flag_defaults_and_validation(monkeypatch) -> None:
    """Verify env resolvers for `UNPACK_SB`, `MOE_PANELS`, and default `LOOP_CACHE=off`."""
    monkeypatch.delenv("COASTLINE_INKLING_UNPACK_SB", raising=False)
    assert resolve_inkling_unpack_sb() == 4
    monkeypatch.setenv("COASTLINE_INKLING_UNPACK_SB", "16")
    assert resolve_inkling_unpack_sb() == 16
    monkeypatch.setenv("COASTLINE_INKLING_UNPACK_SB", "32")
    assert resolve_inkling_unpack_sb() == 32
    monkeypatch.setenv("COASTLINE_INKLING_UNPACK_SB", "10")
    with pytest.raises(ValueError, match="COASTLINE_INKLING_UNPACK_SB"):
        resolve_inkling_unpack_sb()

    monkeypatch.delenv("COASTLINE_INKLING_MOE_PANELS", raising=False)
    assert resolve_inkling_moe_panels() == (192, 768, True)
    monkeypatch.setenv("COASTLINE_INKLING_MOE_PANELS", "0")
    assert resolve_inkling_moe_panels() == (0, 0, False)
    monkeypatch.setenv("COASTLINE_INKLING_MOE_PANELS", "384")
    assert resolve_inkling_moe_panels() == (384, 768, True)
    monkeypatch.setenv("COASTLINE_INKLING_MOE_PANELS", "sep192")
    assert resolve_inkling_moe_panels() == (192, 384, False)
    monkeypatch.setenv("COASTLINE_INKLING_MOE_PANELS", "sep384")
    assert resolve_inkling_moe_panels() == (384, 768, False)
    monkeypatch.setenv("COASTLINE_INKLING_MOE_PANELS", "100")
    with pytest.raises(ValueError, match="COASTLINE_INKLING_MOE_PANELS"):
        resolve_inkling_moe_panels()

    # Astra Rank #2: default loop cache is now "off" (saves 623 MB toward 7.2 GB cap)
    monkeypatch.delenv("COASTLINE_INKLING_LOOP_CACHE", raising=False)
    assert resolve_inkling_loop_cache_mode() == "off"
    monkeypatch.setenv("COASTLINE_INKLING_LOOP_CACHE", "auto")
    assert resolve_inkling_loop_cache_mode() == "off"
    monkeypatch.setenv("COASTLINE_INKLING_LOOP_CACHE", "core")
    assert resolve_inkling_loop_cache_mode() == "core"
    monkeypatch.setenv("COASTLINE_INKLING_LOOP_CACHE", "all")
    assert resolve_inkling_loop_cache_mode() == "all"

    # Inkling auto KV quant aligns with Qwen4 (<=36 GiB -> tq4, >36 GiB -> fp16)
    monkeypatch.delenv("COASTLINE_INKLING_KV_QUANT", raising=False)
    for ram_gib, expected in ((16.0, "tq4"), (24.0, "tq4"), (32.0, "tq4"), (36.0, "tq4"), (48.0, "fp16"), (64.0, "fp16")):
        monkeypatch.setattr("coastline_mlx.inkling2.model._phys_mem_gib", lambda v=ram_gib: v)
        assert resolve_inkling_kv_quant("auto") == expected
    monkeypatch.setenv("COASTLINE_INKLING_KV_QUANT", "fp16")
    monkeypatch.setattr("coastline_mlx.inkling2.model._phys_mem_gib", lambda: 32.0)
    assert resolve_inkling_kv_quant("auto") == "fp16"
    assert resolve_inkling_kv_quant("tq4") == "tq4"
    monkeypatch.delenv("COASTLINE_INKLING_KV_QUANT", raising=False)


@pytest.mark.parametrize("shape", [(1152, 2304), (2304, 1152)])
@pytest.mark.parametrize("with_pass_alpha", [False, True])
def test_amortized_16sb_lut_unpack_and_panel_bit_exact(shape: Tuple[int, int], with_pass_alpha: bool) -> None:
    """Amortized 16-SB/32-SB unpack & output-row panels match 4-SB full unpack 0.0 bit-for-bit across all 9 rates."""
    m, n = shape
    rng = np.random.default_rng(81001 + m + n + int(with_pass_alpha))
    n_experts = 9
    rate_ids = list(range(9))
    arena, offs, rates, cids, luts, row_alpha, pass_alpha = _make_var_moe_arena(
        rng, n_experts, m, n, rate_ids, with_pass_alpha=with_pass_alpha
    )
    exp_ids = mx.arange(n_experts, dtype=mx.uint32)

    w_sb4 = aosoa_unpack_moe_selected(
        arena, offs, rates, cids, luts, row_alpha, exp_ids, m, n, pass_alpha=pass_alpha, sb_per_tg=4
    )
    w_sb16 = aosoa_unpack_moe_selected(
        arena, offs, rates, cids, luts, row_alpha, exp_ids, m, n, pass_alpha=pass_alpha, sb_per_tg=16
    )
    w_sb32 = aosoa_unpack_moe_selected(
        arena, offs, rates, cids, luts, row_alpha, exp_ids, m, n, pass_alpha=pass_alpha, sb_per_tg=32
    )
    mx.eval(w_sb4, w_sb16, w_sb32)
    assert mx.array_equal(w_sb4, w_sb16).item()
    assert mx.array_equal(w_sb4, w_sb32).item()

    panel_sizes = (192, 384) if m == 1152 else (384, 768)
    for psz in panel_sizes:
        panels = [
            var_moe_unpack_panel_f16(
                arena, offs, rates, cids, luts, row_alpha, exp_ids, m, n,
                r0, min(psz, m - r0), pass_alpha=pass_alpha, sb_per_tg=16,
            )
            for r0 in range(0, m, psz)
        ]
        w_cat = mx.concatenate(panels, axis=1)
        mx.eval(w_cat)
        assert w_cat.shape == (n_experts, m, n)
        assert mx.array_equal(w_cat, w_sb4).item()


@pytest.mark.parametrize("panel_rows", [192, 384])
@pytest.mark.parametrize("with_pass_alpha", [False, True])
def test_combined_gate_up_panel_unpack_and_gather_mm_bit_exact(panel_rows: int, with_pass_alpha: bool) -> None:
    """Combined Gate+Up panel unpack + single `mx.gather_mm` matches full unpack bit-for-bit across all 9 rates."""
    rng = np.random.default_rng(82001 + panel_rows + 13 * int(with_pass_alpha))
    m, n = 1152, 2304
    n_experts = 18
    g_rates = [e % 9 for e in range(n_experts)]
    u_rates = [(e * 5 + 3) % 9 for e in range(n_experts)]  # distinct per-expert rates vs Gate!
    ga, go, gr, gc, gl, gal, gpa = _make_var_moe_arena(rng, n_experts, m, n, g_rates, with_pass_alpha=with_pass_alpha)
    ua, uo, ur, uc, ul, ual, upa = _make_var_moe_arena(rng, n_experts, m, n, u_rates, with_pass_alpha=with_pass_alpha)

    exp_ids = mx.arange(n_experts, dtype=mx.uint32)
    wg_full = aosoa_unpack_moe_selected(ga, go, gr, gc, gl, gal, exp_ids, m, n, pass_alpha=gpa, sb_per_tg=4)
    wu_full = aosoa_unpack_moe_selected(ua, uo, ur, uc, ul, ual, exp_ids, m, n, pass_alpha=upa, sb_per_tg=4)

    n_slots = 192
    sorted_e = mx.sort(mx.array(rng.integers(0, n_experts, size=(n_slots,), dtype=np.uint32)))
    xs = mx.array((rng.standard_normal((n_slots, 1, n)) * 0.2).astype(np.float16))

    g_ref = mx.gather_mm(xs, wg_full.swapaxes(-1, -2), rhs_indices=sorted_e, sorted_indices=True)[:, 0, :]
    u_ref = mx.gather_mm(xs, wu_full.swapaxes(-1, -2), rhs_indices=sorted_e, sorted_indices=True)[:, 0, :]

    g_parts, u_parts = [], []
    for r0 in range(0, m, panel_rows):
        rc = min(panel_rows, m - r0)
        w_gu = var_moe_unpack_gate_up_panel_f16(
            ga, go, gr, gc, gl, gal,
            ua, uo, ur, uc, ul, ual,
            exp_ids, m, n, r0, rc,
            g_pa=gpa, u_pa=upa, sb_per_tg=16,
        )
        assert w_gu.shape == (n_experts, 2 * rc, n)
        gu_p = mx.gather_mm(xs, w_gu.swapaxes(-1, -2), rhs_indices=sorted_e, sorted_indices=True)[:, 0, :]
        mx.eval(gu_p)
        g_parts.append(gu_p[:, :rc])
        u_parts.append(gu_p[:, rc:])

    g_got = mx.concatenate(g_parts, axis=-1)
    u_got = mx.concatenate(u_parts, axis=-1)
    mx.eval(g_ref, u_ref, g_got, u_got)
    assert mx.array_equal(g_got, g_ref).item()
    assert mx.array_equal(u_got, u_ref).item()


def test_panelized_moe_layer_prefill_parity_all_modes(monkeypatch) -> None:
    """Verify `COASTLINE_INKLING_MOE_PANELS` (`192`, `384`, `sep192`, `sep384`, `0`) matches `G13_PREFILL=0` 0.0."""
    rng = np.random.default_rng(83001)
    cfg = CoastlineInkling2Config()
    luts = mx.array((rng.standard_normal((16, 4096)) * 0.15).astype(np.float16))

    def _make_proj(out_dim: int, in_dim: int, rate_shift: int) -> CoastlineVariableMoEProj:
        chunks, offs, rids, cids = [], [], [], []
        cur = 0
        for e in range(cfg.n_routed_experts):
            # Mix low rates (0.75/1.00/1.25 bpw) to test mixed-rate decoding while keeping test RAM compact
            rid = (e + rate_shift) % 3
            bpb = BYTES_PER_BLOCK[rid]
            arr = rng.integers(0, 256, size=((out_dim // 16) * (in_dim // 16) * bpb,), dtype=np.uint8)
            chunks.append(arr)
            offs.append(cur)
            cur += arr.size
            rids.append(rid)
            cids.append((e + rate_shift) % 16)
        return CoastlineVariableMoEProj(
            arena=mx.array(np.concatenate(chunks), dtype=mx.uint8),
            offsets=mx.array(offs, dtype=mx.uint32),
            rates=mx.array(rids, dtype=mx.uint8),
            cids=mx.array(cids, dtype=mx.uint8),
            luts=luts,
            row_alpha=mx.array(rng.uniform(0.5, 1.4, size=(cfg.n_routed_experts, out_dim)).astype(np.float16)),
            pass_row_alpha=mx.array(rng.uniform(0.8, 1.2, size=(2, cfg.n_routed_experts, out_dim)).astype(np.float16)),
            out_dim=out_dim,
            in_dim=in_dim,
        )

    lyr = CoastlineInkling2Layer.__new__(CoastlineInkling2Layer)
    lyr.cfg = cfg
    lyr.router_w = mx.array((rng.standard_normal((cfg.n_routed_experts, 2304)) * 0.1).astype(np.float16)).astype(mx.bfloat16)
    lyr.router_b = mx.array((rng.standard_normal((cfg.n_routed_experts,)) * 0.05).astype(np.float32))
    lyr._all_experts = mx.arange(cfg.n_routed_experts, dtype=mx.uint32)
    lyr._low_mem_prefill = False
    lyr.moe_gate = _make_proj(1152, 2304, 0)
    lyr.moe_up = _make_proj(1152, 2304, 1)
    lyr.moe_down = _make_proj(2304, 1152, 2)
    lyr.moe_mid_signs = mx.array(rng.choice([-1.0, 1.0], size=(1152,)).astype(np.float32))
    lyr.moe_out_signs = mx.array(rng.choice([-1.0, 1.0], size=(2304,)).astype(np.float32))

    t_len = 384
    m_raw = mx.array((rng.standard_normal((t_len, 2304)) * 0.2).astype(np.float16)).astype(mx.bfloat16)
    m_mix = mx.array((rng.standard_normal((t_len, 2304)) * 0.2).astype(np.float32))

    monkeypatch.setenv("COASTLINE_INKLING_FUSED_MOE_MMA", "0")
    monkeypatch.setenv("COASTLINE_PREFILL_MOE_TOPK", "0")
    monkeypatch.setenv("COASTLINE_INKLING_G13_PREFILL", "0")
    dn_ref, rw_ref = lyr._run_moe_down_rot(m_raw, m_mix, pass_id=1)
    bf16_ref = fused_top8_inv2304(dn_ref, rw_ref, lyr.moe_out_signs)
    mx.eval(dn_ref, rw_ref, bf16_ref)

    monkeypatch.setenv("COASTLINE_INKLING_G13_PREFILL", "1")
    for mode in ("0", "192", "384", "sep192", "sep384"):
        monkeypatch.setenv("COASTLINE_INKLING_MOE_PANELS", mode)
        dn_got, rw_got = lyr._run_moe_down_rot(m_raw, m_mix, pass_id=1)
        bf16_got = lyr._run_moe_prefill_to_bf16(m_raw, m_mix, pass_id=1)
        mx.eval(dn_got, rw_got, bf16_got)
        assert float(mx.max(mx.abs(rw_got - rw_ref)).item()) == 0.0, f"rw mismatch in mode={mode}"
        assert float(mx.max(mx.abs(dn_got - dn_ref)).item()) == 0.0, f"dn mismatch in mode={mode}"
        assert float(mx.max(mx.abs(bf16_got.astype(mx.float32) - bf16_ref.astype(mx.float32))).item()) == 0.0, (
            f"fused bf16 mismatch in mode={mode}"
        )


# ==============================================================================
# 2. 2-State Streamed Pass Messages & FP16-Input Fused MoE Epilogues
# ==============================================================================


@pytest.mark.parametrize("t_len", [16, 128, 384])
def test_streamed_pass_messages_exact_parity(t_len: int) -> None:
    """2-state factored streamed pass messages match materialized `[T, 12, 4, 2304]` FP32 messages."""
    rng = np.random.default_rng(84001 + t_len)
    cfg = CoastlineInkling2Config()
    model = CoastlineInkling2Model.__new__(CoastlineInkling2Model)
    model.config = cfg
    model.message_query = mx.array((rng.standard_normal((12, 4, cfg.hidden_size)) * 0.1).astype(np.float32))
    model.message_query_flat = model.message_query.reshape(48, cfg.hidden_size)

    prev_blk = mx.array((rng.standard_normal((t_len, cfg.hidden_size)) * 0.25).astype(np.float16)).astype(mx.bfloat16)
    prev_h = mx.array((rng.standard_normal((t_len, cfg.hidden_size)) * 0.25).astype(np.float16)).astype(mx.bfloat16)

    all_msgs = model._compute_pass_messages([prev_blk], prev_h)
    normed, weights = model._compute_pass_messages_factored([prev_blk], prev_h)
    assert normed.shape == (t_len, 2, cfg.hidden_size)
    assert weights.shape == (t_len, 12, 4, 2)

    streamed_layers = [weights[:, j, :, :] @ normed for j in range(12)]
    streamed = mx.stack(streamed_layers, axis=1)
    mx.eval(all_msgs, streamed)
    assert streamed.shape == all_msgs.shape
    max_diff = float(mx.max(mx.abs(streamed - all_msgs)).item())
    assert max_diff < 1e-6, f"Streamed pass messages diverged: max_diff={max_diff}"


def test_fp16_input_fused_swiglu_and_indirect_inv_order_topk_bit_exact() -> None:
    """FP16-input/FP16-output SwiGLU and FP16-input indirect `inv_order` top-K combine match FP32 ref 0.0."""
    rng = np.random.default_rng(85001)
    b_tok = 64

    # 1) FP16-input & FP16-output fused_inv1152_swiglu_fwd1152
    g_f16 = mx.array((rng.standard_normal((b_tok * 8, 1152)) * 0.6).astype(np.float16))
    u_f16 = mx.array((rng.standard_normal((b_tok * 8, 1152)) * 0.6).astype(np.float16))
    mid_signs = mx.array(rng.choice([-1.0, 1.0], size=(1152,)).astype(np.float32))

    ref_f32 = fused_inv1152_swiglu_fwd1152(g_f16.astype(mx.float32), u_f16.astype(mx.float32), mid_signs)
    got_f32 = fused_inv1152_swiglu_fwd1152(g_f16, u_f16, mid_signs, out_dtype=mx.float32)
    got_f16 = fused_inv1152_swiglu_fwd1152(g_f16, u_f16, mid_signs, out_dtype=mx.float16)
    mx.eval(ref_f32, got_f32, got_f16)
    assert got_f16.dtype == mx.float16 and got_f32.dtype == mx.float32
    assert mx.array_equal(got_f32, ref_f32).item()
    assert mx.array_equal(got_f16, ref_f32.astype(mx.float16)).item()

    # 2) FP16-input + indirect `inv_order` fused_topk_inv2304 across top_k in (4, 6, 8)
    out_signs = mx.array(rng.choice([-1.0, 1.0], size=(2304,)).astype(np.float32))
    for top_k in (4, 6, 8):
        n_slots = b_tok * top_k
        dc_sorted_f16 = mx.array((rng.standard_normal((n_slots, 2304)) * 0.35).astype(np.float16))
        rw = mx.array(rng.uniform(0.2, 1.8, size=(b_tok, top_k)).astype(np.float32))
        perm_np = rng.permutation(n_slots).astype(np.uint32)
        inv_u32 = mx.array(perm_np, dtype=mx.uint32)
        inv_i32 = mx.array(perm_np.astype(np.int32), dtype=mx.int32)

        ref_out = fused_top8_inv2304(
            dc_sorted_f16[inv_u32].astype(mx.float32).reshape(b_tok, top_k, 2304), rw, out_signs
        )
        got_u32 = fused_topk_inv2304(dc_sorted_f16, rw, out_signs, inv_order=inv_u32)
        got_i32 = fused_topk_inv2304(dc_sorted_f16, rw, out_signs, inv_order=inv_i32)
        got_f32_inv = fused_topk_inv2304(dc_sorted_f16.astype(mx.float32), rw, out_signs, inv_order=inv_u32)
        mx.eval(ref_out, got_u32, got_i32, got_f32_inv)
        assert mx.array_equal(got_u32, ref_out).item()
        assert mx.array_equal(got_i32, ref_out).item()
        assert mx.array_equal(got_f32_inv, ref_out).item()


# ==============================================================================
# 3. Virtual-Append Multi-Query Local Ring Attention & Functional Alias Safety
# ==============================================================================


@pytest.mark.parametrize("b_len", [1, 2, 4, 6, 7])
@pytest.mark.parametrize("init_offset", [0, 50, 254, 1021, 4096, 4321])
def test_gqa_virtual_ring_verify_bit_exact_vs_sequential(
    b_len: int,
    init_offset: int,
    monkeypatch,
) -> None:
    """Verify `gqa_online_verify_ring_virtual_rel` matches sequential append+decode 0.0 and leaves ring untouched."""
    rng = np.random.default_rng(86001 + b_len * 37 + init_offset)
    window = 1024
    rel_extent = 1024

    # Build a populated ring cache with exact offset & ring_ptr
    kv_seq = VisitKVCache(is_ring=True, window=window)
    kv_virt = VisitKVCache(is_ring=True, window=window)
    if init_offset > 0:
        # Populate in chunks up to init_offset
        pos = 0
        while pos < init_offset:
            step = min(1024, init_offset - pos)
            kc = mx.array((rng.standard_normal((step, 8, 128)) * 0.25).astype(np.float16))
            vc = mx.array((rng.standard_normal((step, 8, 128)) * 0.25).astype(np.float16))
            kv_seq.append(kc, vc)
            kv_virt.append(kc, vc)
            pos += step
    mx.eval(kv_seq.k, kv_seq.v, kv_virt.k, kv_virt.v)
    assert kv_virt.offset == init_offset
    assert kv_virt.ring_ptr == (init_offset % window)

    k_ring_orig = mx.array(kv_virt.k)
    v_ring_orig = mx.array(kv_virt.v)
    mx.eval(k_ring_orig, v_ring_orig)

    q = mx.array((rng.standard_normal((b_len, 24, 128)) * 0.25).astype(np.float16)).astype(mx.bfloat16)
    k_new = mx.array((rng.standard_normal((b_len, 8, 128)) * 0.25).astype(np.float16))
    v_new = mx.array((rng.standard_normal((b_len, 8, 128)) * 0.25).astype(np.float16))
    r_raw = mx.array((rng.standard_normal((b_len, 24, 16)) * 0.2).astype(np.float16)).astype(mx.bfloat16)
    rel_scale = mx.array((rng.standard_normal((24, 16)) * 0.5).astype(np.float32))
    rel_proj_t = mx.array((rng.standard_normal((rel_extent, 16)) * 0.1).astype(np.float32))
    sinks = mx.array((rng.standard_normal((b_len, 24)) + 1.5).astype(np.float32))
    gate = mx.array((rng.standard_normal((b_len, 3072)) * 0.5).astype(np.float16)).astype(mx.bfloat16)

    # Virtual-append 1-dispatch multi-query attention
    out_virt = gqa_online_verify_ring_virtual_rel(
        q, kv_virt.k, kv_virt.v, k_new, v_new, r_raw, rel_scale, rel_proj_t, sinks, gate,
        old_offset=kv_virt.offset, old_ring_ptr=kv_virt.ring_ptr, window=window, rel_extent=rel_extent,
    )

    # Sequential append + G13 Split-K decode reference
    monkeypatch.setenv("COASTLINE_INKLING_G13_GQA", "1")
    seq_rows = []
    for j in range(b_len):
        nv, old, qa, ka = kv_seq.append(k_new[j : j + 1], v_new[j : j + 1])
        seq_rows.append(
            gqa_online_decode_rel(
                q[j : j + 1], kv_seq.k, kv_seq.v, r_raw[j : j + 1],
                rel_scale, rel_proj_t, sinks[j : j + 1], gate[j : j + 1],
                is_ring=True, n_valid=nv, oldest=old, q_start_abs=qa, k_start_abs=ka,
            )
        )
    out_seq = mx.concatenate(seq_rows, axis=0)
    mx.eval(out_virt, out_seq, kv_virt.k, kv_virt.v)

    assert out_virt.shape == (b_len, 3072)
    # Must be 0.0 bit-identical when crossing same Split-K regime, and tight (< 1e-5) across the 256 boundary
    max_diff = float(mx.max(mx.abs(out_virt - out_seq)).item())
    if init_offset != 254:
        assert max_diff == 0.0, f"B={b_len}, offset={init_offset}: max_diff={max_diff}"
    else:
        assert max_diff < 1e-5, f"B={b_len}, offset={init_offset}: max_diff={max_diff}"

    # Original ring arrays and metadata MUST be completely untouched!
    assert kv_virt.offset == init_offset
    assert kv_virt.ring_ptr == (init_offset % window)
    assert mx.array_equal(kv_virt.k, k_ring_orig).item()
    assert mx.array_equal(kv_virt.v, v_ring_orig).item()


def test_visit_kv_cache_functional_append_prevents_snapshot_aliasing() -> None:
    """Functional `VisitKVCache.append()` leaves saved ring descriptors immutable even after wrap overwrites."""
    rng = np.random.default_rng(87001)
    w = 16
    kv = VisitKVCache(is_ring=True, window=w, n_kv=2, head_dim=8)
    k_init = mx.array(rng.standard_normal((w, 2, 8)).astype(np.float16))
    v_init = mx.array(rng.standard_normal((w, 2, 8)).astype(np.float16))
    kv.append(k_init, v_init)
    mx.eval(kv.k, kv.v)

    # Save shallow references to the Python mx.array objects (as a snapshot would)
    snap_k, snap_v = kv.k, kv.v
    snap_k_ref = np.asarray(snap_k).copy()
    snap_v_ref = np.asarray(snap_v).copy()

    # Overwrite slots 0..3 via append -> MUST rebind `kv.k`/`kv.v` without mutating `snap_k`/`snap_v`!
    k_over = mx.full((4, 2, 8), 77.0, dtype=mx.float16)
    v_over = mx.full((4, 2, 8), -55.0, dtype=mx.float16)
    kv.append(k_over, v_over)
    mx.eval(kv.k, kv.v, snap_k, snap_v)

    assert kv.k is not snap_k and kv.v is not snap_v
    assert np.array_equal(np.asarray(snap_k), snap_k_ref)
    assert np.array_equal(np.asarray(snap_v), snap_v_ref)
    assert float(kv.k[0, 0, 0].item()) == 77.0
    assert float(kv.v[3, 0, 0].item()) == -55.0


@pytest.mark.parametrize("n_keep", [0, 1, 3, 6])
def test_virtual_ring_verify_commit_lifecycle_bit_exact(n_keep: int, monkeypatch) -> None:
    """Full layer verify + `commit_verify(n_keep)` keeps ring untouched during verify and matches legacy/B=1 0.0."""
    rng = np.random.default_rng(88001 + n_keep)
    cfg = CoastlineInkling2Config()
    lyr = _build_synthetic_local_layer(0, cfg, seed=88010)

    # Pre-fill local ring at visit 0 to offset=1022 (so B=6 crosses wrap boundary 1024!)
    init_off = 1022
    k_pref = mx.array((rng.standard_normal((init_off, 8, 128)) * 0.2).astype(np.float16))
    v_pref = mx.array((rng.standard_normal((init_off, 8, 128)) * 0.2).astype(np.float16))
    kc0 = mx.array((rng.standard_normal((3, 1024)) * 0.1).astype(np.float32))
    vc0 = mx.array((rng.standard_normal((3, 1024)) * 0.1).astype(np.float32))
    ac0 = mx.array((rng.standard_normal((3, 2304)) * 0.1).astype(np.float32))
    mc0 = mx.array((rng.standard_normal((3, 2304)) * 0.1).astype(np.float32))

    def _make_prefilled_cache() -> CoastlineInkling2Cache:
        c = CoastlineInkling2Cache(cfg, kv_quant="fp16")
        c.kv[0].append(k_pref, v_pref)
        c.k_conv[0] = mx.array(kc0)
        c.v_conv[0] = mx.array(vc0)
        c.attn_conv[0] = mx.array(ac0)
        c.mlp_conv[0] = mx.array(mc0)
        mx.eval(c.kv[0].k, c.kv[0].v, c.k_conv[0], c.v_conv[0], c.attn_conv[0], c.mlp_conv[0])
        return c

    b_ver = 6
    x_ver = mx.array((rng.standard_normal((b_ver, 2304)) * 0.2).astype(np.float16)).astype(mx.bfloat16)

    # 1) Virtual-append verify path
    monkeypatch.setenv("COASTLINE_INKLING_G13_GQA", "1")
    monkeypatch.setenv("COASTLINE_INKLING_VIRTUAL_RING_ATTN", "1")
    c_virt = _make_prefilled_cache()
    orig_k_ref = c_virt.kv[0].k
    orig_v_ref = c_virt.kv[0].v
    orig_k_np = np.asarray(orig_k_ref).copy()
    orig_v_np = np.asarray(orig_v_ref).copy()

    c_virt.begin_verify_snapshot(b_ver)
    y_virt = lyr(x_ver, [], c_virt, visit_idx=0, pass_id=0)
    mx.eval(y_virt)

    # BEFORE commit_verify: original ring arrays & metadata MUST be completely untouched!
    assert c_virt.kv[0].offset == init_off
    assert c_virt.kv[0].ring_ptr == init_off
    assert c_virt.kv[0].k is orig_k_ref and c_virt.kv[0].v is orig_v_ref
    assert np.array_equal(np.asarray(c_virt.kv[0].k), orig_k_np)
    assert np.array_equal(np.asarray(c_virt.kv[0].v), orig_v_np)

    c_virt.commit_verify(n_keep)
    mx.eval(c_virt.kv[0].k, c_virt.kv[0].v, c_virt.k_conv[0], c_virt.v_conv[0], c_virt.attn_conv[0], c_virt.mlp_conv[0])

    # 2) Legacy sequential verify + rollback path
    monkeypatch.setenv("COASTLINE_INKLING_VIRTUAL_RING_ATTN", "0")
    c_leg = _make_prefilled_cache()
    c_leg.begin_verify_snapshot(b_ver)
    y_leg = lyr(x_ver, [], c_leg, visit_idx=0, pass_id=0)
    mx.eval(y_leg)
    c_leg.commit_verify(n_keep)
    mx.eval(c_leg.kv[0].k, c_leg.kv[0].v, c_leg.k_conv[0], c_leg.v_conv[0], c_leg.attn_conv[0], c_leg.mlp_conv[0])

    assert float(mx.max(mx.abs(y_virt.astype(mx.float32) - y_leg.astype(mx.float32))).item()) == 0.0
    assert c_virt.kv[0].offset == init_off + n_keep
    assert c_virt.kv[0].ring_ptr == (init_off + n_keep) % 1024
    assert c_virt.kv[0].offset == c_leg.kv[0].offset
    assert c_virt.kv[0].ring_ptr == c_leg.kv[0].ring_ptr
    assert mx.array_equal(c_virt.kv[0].k, c_leg.kv[0].k).item()
    assert mx.array_equal(c_virt.kv[0].v, c_leg.kv[0].v).item()
    assert mx.array_equal(c_virt.k_conv[0], c_leg.k_conv[0]).item()
    assert mx.array_equal(c_virt.v_conv[0], c_leg.v_conv[0]).item()
    assert mx.array_equal(c_virt.attn_conv[0], c_leg.attn_conv[0]).item()
    assert mx.array_equal(c_virt.mlp_conv[0], c_leg.mlp_conv[0]).item()


# ==============================================================================
# 4. 2D Parallel Short-Convs & Transposed Coalesced Prefill Router
# ==============================================================================


@pytest.mark.parametrize("t_len", [1, 3, 63, 64, 65, 130, 384])
@pytest.mark.parametrize("channels", [1024, 2304])
@pytest.mark.parametrize("with_res", [False, True])
def test_2d_parallel_static_short_conv_bit_exact(t_len: int, channels: int, with_res: bool) -> None:
    """2D `(channel, time_tile=64)` static short-conv matches serial 1-token reference 0.0 bit-for-bit."""
    rng = np.random.default_rng(89001 + t_len * 7 + channels + int(with_res))
    x_bf16 = mx.array((rng.standard_normal((t_len, channels)) * 0.4).astype(np.float16)).astype(mx.bfloat16)
    st0 = mx.array((rng.standard_normal((3, channels)) * 0.4).astype(np.float32))
    cw = mx.array((rng.standard_normal((channels, 4)) * 0.25).astype(np.float32))
    res = mx.array((rng.standard_normal((t_len, channels)) * 0.3).astype(np.float32)) if with_res else None

    for out_bf16 in (True, False):
        y_2d, st_2d = static_short_conv(x_bf16, st0, cw, residual=res, out_bf16=out_bf16)
        # Step-by-step serial reference (t=1 never uses multi-tile halo!)
        st_cur = st0
        y_steps = []
        for i in range(t_len):
            r_i = res[i : i + 1] if res is not None else None
            yi, st_cur = static_short_conv(x_bf16[i : i + 1].astype(mx.float32), st_cur, cw, residual=r_i, out_bf16=out_bf16)
            y_steps.append(yi)
        y_ref = mx.concatenate(y_steps, axis=0)
        mx.eval(y_2d, st_2d, y_ref, st_cur)
        assert mx.array_equal(y_2d, y_ref).item()
        assert mx.array_equal(st_2d, st_cur).item()


@pytest.mark.parametrize("t_len", [1, 3, 63, 64, 65, 130, 384])
def test_2d_parallel_dynamic_short_conv_bit_exact(t_len: int) -> None:
    """2D `(channel, time_tile=64)` dynamic short-conv matches serial 1-token reference 0.0 bit-for-bit."""
    rng = np.random.default_rng(90001 + t_len)
    x_bf16 = mx.array((rng.standard_normal((t_len, 1024)) * 0.4).astype(np.float16)).astype(mx.bfloat16)
    st0 = mx.array((rng.standard_normal((3, 1024)) * 0.4).astype(np.float32))
    sw = mx.array((rng.standard_normal((4, 1024)) * 0.25).astype(np.float32))
    dw = mx.array((rng.standard_normal((t_len, 8, 4)) * 0.2).astype(np.float32))

    y_2d, st_2d = dynamic_short_conv(x_bf16, st0, sw, dw)
    st_cur = st0
    y_steps = []
    for i in range(t_len):
        yi, st_cur = dynamic_short_conv(x_bf16[i : i + 1].astype(mx.float32), st_cur, sw, dw[i : i + 1])
        y_steps.append(yi)
    y_ref = mx.concatenate(y_steps, axis=0)
    mx.eval(y_2d, st_2d, y_ref, st_cur)
    assert mx.array_equal(y_2d, y_ref).item()
    assert mx.array_equal(st_2d, st_cur).item()


def test_transposed_prefill_router_bit_exact_and_lowest_index_ties() -> None:
    """Transposed `[2304, 128]` prefill router matches non-transposed 0.0 and preserves lowest-index ties."""
    rng = np.random.default_rng(91001)
    b = 96
    x = mx.array((rng.standard_normal((b, 2304)) * 0.25).astype(np.float16)).astype(mx.bfloat16)
    w = mx.array((rng.standard_normal((128, 2304)) * 0.08).astype(np.float16)).astype(mx.bfloat16)
    w_t = mx.contiguous(w.T)
    bias = mx.array((rng.standard_normal((128,)) * 0.05).astype(np.float32))

    idx_row, rw_row = fused_sigmoid_topk8_router(x, w, bias)
    idx_col, rw_col = fused_sigmoid_topk8_router(x, w, bias, gate_w_t=w_t)
    mx.eval(idx_row, rw_row, idx_col, rw_col)
    assert mx.array_equal(idx_row, idx_col).item()
    assert mx.array_equal(rw_row, rw_col).item()

    # Exact lowest-index tie-breaking: identical weights & biases -> MUST pick [0, 1, 2, 3, 4, 5, 6, 7]
    w_zero = mx.zeros((128, 2304), dtype=mx.bfloat16)
    w_zero_t = mx.zeros((2304, 128), dtype=mx.bfloat16)
    b_tie = mx.zeros((128,), dtype=mx.float32)
    b_tie_arr = np.zeros((128,), dtype=np.float32)
    b_tie_arr[[5, 19, 31, 32, 63, 64, 95, 96, 127]] = 2.0  # 9-way tie across all 4 SIMD groups!
    b_tie_mx = mx.array(b_tie_arr, dtype=mx.float32)

    idx_all_tie, rw_all_tie = fused_sigmoid_topk8_router(x[:4], w_zero, b_tie, gate_w_t=w_zero_t)
    idx_9_tie, _ = fused_sigmoid_topk8_router(x[:4], w_zero, b_tie_mx, gate_w_t=w_zero_t)
    mx.eval(idx_all_tie, rw_all_tie, idx_9_tie)
    for r in range(4):
        assert idx_all_tie[r].tolist() == [0, 1, 2, 3, 4, 5, 6, 7]
        assert idx_9_tie[r].tolist() == [5, 19, 31, 32, 63, 64, 95, 96]
        assert float(mx.max(mx.abs(rw_all_tie[r] - 1.0)).item()) < 1e-6


# ==============================================================================
# 5. Strictly Causal `sparse_global_prefill_gqa_rel_sink` (Non-Tile-Aligned!)
# ==============================================================================


def test_sparse_global_prefill_strict_non_tile_aligned_causality_and_min_budget(monkeypatch) -> None:
    """Perturbing `q[2500:]` (inside tile `[2496..2559]`) leaves `out[:2500]` 0.0 bit-identical, and min budget never truncates rel-band."""
    monkeypatch.delenv("COASTLINE_INKLING_SPARSE_GLOBAL_PREFILL", raising=False)
    assert resolve_inkling_sparse_global_prefill_budget() == 0

    rng = np.random.default_rng(92001)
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

    out_base = sparse_global_prefill_gqa_rel_sink(q, k, v, rel, sinks, 0, 0, rel_ext, budget=budget)

    # 1) Non-tile-aligned future QUERY perturbation at p=2500 (strictly inside 64-tok tile [2496..2559]!)
    q_pert = mx.concatenate([q[:2500], -20.0 * q[2500:] + 7.5], axis=0)
    out_q_pert = sparse_global_prefill_gqa_rel_sink(q_pert, k, v, rel, sinks, 0, 0, rel_ext, budget=budget)

    # 2) Simultaneous non-tile-aligned future Q/K/V/rel/sinks perturbation at p=2500
    k_pert = mx.concatenate([k[:2500], -10.0 * k[2500:] + 3.0], axis=0)
    v_pert = mx.concatenate([v[:2500], -10.0 * v[2500:] - 2.0], axis=0)
    rel_pert = mx.concatenate([rel[:2500], rel[2500:] + 15.0], axis=0)
    sinks_pert = mx.concatenate([sinks[:2500], sinks[2500:] + 25.0], axis=0)
    out_all_pert = sparse_global_prefill_gqa_rel_sink(
        q_pert, k_pert, v_pert, rel_pert, sinks_pert, 0, 0, rel_ext, budget=budget
    )

    # 3) Hard sequence truncation to length 2500 MUST match `out_base[:2500]` 0.0 bit-identically!
    out_trunc = sparse_global_prefill_gqa_rel_sink(
        q[:2500], k[:2500], v[:2500], rel[:2500], sinks[:2500], 0, 0, rel_ext, budget=budget
    )
    mx.eval(out_base, out_q_pert, out_all_pert, out_trunc)

    assert float(mx.max(mx.abs(out_base[:2500].astype(mx.float32) - out_q_pert[:2500].astype(mx.float32))).item()) == 0.0
    assert float(mx.max(mx.abs(out_base[:2500].astype(mx.float32) - out_all_pert[:2500].astype(mx.float32))).item()) == 0.0
    assert float(mx.max(mx.abs(out_base[:2500].astype(mx.float32) - out_trunc.astype(mx.float32))).item()) == 0.0

    # 4) Undersized budget (512 < 1024 + 64 + 64 = 1152) MUST NOT truncate the 1024-band rel_logits!
    rel_edge = np.zeros_like(rel_np)
    rel_edge[:, :, 1020] = 45.0  # near the far edge of the 1024-token relative-position band!
    rel_edge_mx = mx.array(rel_edge)
    ex_edge = flash_prefill_gqa_rel_sink(q, k, v, rel_edge_mx, sinks, 0, 0, False, 0, rel_ext)
    sp_small_b = sparse_global_prefill_gqa_rel_sink(q, k, v, rel_edge_mx, sinks, 0, 0, rel_ext, budget=512)
    mx.eval(ex_edge, sp_small_b)
    cos_edge, rel_err_edge = _cos_sim_and_rel_l2(sp_small_b[2048:], ex_edge[2048:])
    assert cos_edge > 0.9999 and rel_err_edge < 1e-2
