"""Optimized Metal MoE Routing, Bucketing, Combine & Weight-Warm Kernels for Qwen4-35B-A3B.

Ports transferable `mlxfast-qwen4-35b-a3b-engine` MoE & cache-warming optimizations into
Coastline-MLX without touching dense weight layouts or losing FP32 parity:

  1. Wave 2.1 Verify Small-Batch (`2 <= B <= 8`) MoE Fused Routing & Combine:
       - `qwen4_moe_smallb_router_sgate_gemv`:
           1-launch weight-stationary BF16 GEMV for `router_w [N, H]` + `shared_gate_w [1, H]`
           (`grid=(32, N+1, 1)`, `tg=(32, 2, 1)`, 0 B TG SRAM) reading each weight row ONCE
           across `R <= 8` tokens with `qwen4_lane_sum<8>` butterfly (9 shuffles vs 40!).
       - `qwen4_moe_smallb_route_and_bucket`:
           1-TG (`256` threads, 256 B TG SRAM) kernel fusing exact FP32 softmax + top-8 +
           optional renormalization + `qwen4_moe_smallb_bucket_256` (7-8 launches -> 1 launch!).
       - `qwen4_moe_smallb_combine_invbasis_hcinject` & `qwen4_moe_smallb_combine_invbasis`:
           1-launch (`grid=(B*256, 1, 1)`, `tg=(256, 1, 1)`, 8.0 KB TG SRAM) kernel fusing
           canonical `k=0..7` routed reduce + `sh_down_rot * s_gate` + `inv_Basis_2048` +
           4-stream HyperConnection residual inject!
  2. Wave 3.2 Prefill MoE Fast Routing & Zero-Atomic Counting Sort:
       - `qwen4_moe_prefill_softmax_topk`:
           1-SG/row (`tg=(32, 4, 1)`, 0 B TG SRAM, 0 barriers) exact FP32 softmax + top-K
           (`1 <= K <= 8`) + optional normalization for any `N_tok >= 1`.
       - `qwen4_moe_prefill_counting_sort_tiles`:
           1-TG (`512` threads = 16 SGs, 8.2 KB TG SRAM) zero-atomic stable counting sort +
           two-class (`BM=32` / `BM=16`) tile descriptor builder for `P = N_tok * K < 65536`,
           replacing `mx.argsort` + `prepare_perm` + `build_var_tiles` (4-5 launches -> 1!).
  3. Wave 5.1 Opt-in SLC Weight Warming (`COASTLINE_QWEN4_SLC_WARM`, default `"0"`):
       - `qwen4_slc_touch`:
           16 TGs x 256 threads XORing 1 `uint32` word per 128-byte cache line up to
           `max_kb * 1024` bytes into a 1-element sink, chained with `mx.depends`.
"""

from __future__ import annotations

import functools
import math
from typing import Optional, Tuple

import mlx.core as mx

from coastline_mlx._device import resolve_g13_bool_flag
from coastline_mlx.qwen4.basis import _FWHT_POW2_HEADER

_INV_SQRT_2048: float = 1.0 / math.sqrt(2048.0)


def _always_true() -> bool:
    return True


# ==============================================================================
# Environment Feature Flags
# ==============================================================================


def qwen4_verify_moe_fused_route_enabled() -> bool:
    """Return True when `COASTLINE_QWEN4_VERIFY_MOE_FUSED_ROUTE` is enabled (default `'1'`)."""
    return resolve_g13_bool_flag(
        "COASTLINE_QWEN4_VERIFY_MOE_FUSED_ROUTE",
        default_on_g13=True,
        detector=_always_true,
    )


def qwen4_verify_moe_fused_combine_enabled() -> bool:
    """Return True when `COASTLINE_QWEN4_VERIFY_MOE_FUSED_COMBINE` is enabled (default `'1'`)."""
    return resolve_g13_bool_flag(
        "COASTLINE_QWEN4_VERIFY_MOE_FUSED_COMBINE",
        default_on_g13=True,
        detector=_always_true,
    )


def qwen4_prefill_fast_route_enabled() -> bool:
    """Return True when `COASTLINE_QWEN4_PREFILL_FAST_ROUTE` is enabled (default `'1'`)."""
    return resolve_g13_bool_flag(
        "COASTLINE_QWEN4_PREFILL_FAST_ROUTE",
        default_on_g13=True,
        detector=_always_true,
    )


def qwen4_prefill_count_sort_enabled() -> bool:
    """Return True when `COASTLINE_QWEN4_PREFILL_COUNT_SORT` is enabled (default `'1'`)."""
    return resolve_g13_bool_flag(
        "COASTLINE_QWEN4_PREFILL_COUNT_SORT",
        default_on_g13=True,
        detector=_always_true,
    )


def qwen4_slc_warm_enabled() -> bool:
    """Return True when `COASTLINE_QWEN4_SLC_WARM=1` (opt-in benchmark-gated; default `'0'`)."""
    return resolve_g13_bool_flag(
        "COASTLINE_QWEN4_SLC_WARM",
        default_on_g13=False,
    )


# ==============================================================================
# Shared Metal Headers
# ==============================================================================

_LANE_SUM_HEADER = r"""
// Shared-prefix butterfly reduction: lane l ends with exact simd_sum(v[l % N]).
// Reduces N=8 independent sums in 9 simd_shuffle_xor exchanges instead of 40.
template <int M, int STRIDE>
struct Qwen4LaneHalve {
    static inline float run(const thread float* v, uint lane) {
        const bool upper = (lane & uint(STRIDE)) != 0u;
        float next[M / 2];
        MLX_MTL_PRAGMA_UNROLL
        for (int i = 0; i < M / 2; ++i) {
            const float keep = upper ? v[2 * i + 1] : v[2 * i];
            const float send = upper ? v[2 * i] : v[2 * i + 1];
            next[i] = keep + metal::simd_shuffle_xor(send, ushort(STRIDE));
        }
        return Qwen4LaneHalve<M / 2, 2 * STRIDE>::run(next, lane);
    }
};

template <int STRIDE>
struct Qwen4LaneHalve<1, STRIDE> {
    static inline float run(const thread float* v, uint) {
        float x = v[0];
        MLX_MTL_PRAGMA_UNROLL
        for (int s = STRIDE; s < 32; s *= 2) {
            x = x + metal::simd_shuffle_xor(x, ushort(s));
        }
        return x;
    }
};

template <int N>
inline float qwen4_lane_sum(const thread float* v, uint lane) {
    static_assert(
        N == 1 || N == 2 || N == 4 || N == 8 || N == 16,
        "qwen4_lane_sum: N must be a power of two <= 16"
    );
    return Qwen4LaneHalve<N, 1>::run(v, lane);
}
"""


# ==============================================================================
# 1. Wave 2.1: Small-Batch Weight-Stationary Router + Shared-Gate GEMV (0 B TG)
# ==============================================================================


@functools.lru_cache(maxsize=None)
def _get_smallb_router_sgate_gemv_kernel():
    """Wave-balanced 1-launch weight-stationary BF16 GEMV for `router_w [N, K]` + `shared_gate_w [1, K]` (`1 <= R <= 16`).

    Grid: `(32, ceil(N / 2) * 2, 1)` (exact 128 TGs for `N = 256`!), Threadgroup: `(32, 2, 1)`, TG SRAM: 0 B.
    Folds row `N` (`shared_gate_w`) onto `row == 0` (`tg=0, sg=0`), eliminating the 129th tail TG on all 40 layers
    while reusing the same `acc[CAP]` registers (0 register overhead on rows `1..N-1`).
    """
    source = r"""
        constexpr uint TN = 4u;
        constexpr uint BLOCK_K = 32u * TN; // 128 elements per iter
        const uint lane = thread_position_in_threadgroup.x; // 0..31
        const uint row = thread_position_in_grid.y;         // 0..N-1
        if (row >= uint(N)) {
            return;
        }

        const device bfloat16_t* mat = router_w + size_t(row) * size_t(K);

        float acc[CAP];
        MLX_MTL_PRAGMA_UNROLL
        for (uint r = 0u; r < uint(CAP); ++r) {
            acc[r] = 0.0f;
        }

        uint bn = lane * TN;
        _Pragma("clang loop unroll_count(4)")
        for (uint i = 0u; i < uint(K) / BLOCK_K; ++i) {
            uint2 wv = *reinterpret_cast<const device uint2*>(mat + bn);
            const thread bfloat16_t* wb = reinterpret_cast<const thread bfloat16_t*>(&wv);
            float w0 = float(wb[0]);
            float w1 = float(wb[1]);
            float w2 = float(wb[2]);
            float w3 = float(wb[3]);
            MLX_MTL_PRAGMA_UNROLL
            for (uint r = 0u; r < uint(R); ++r) {
                uint2 xv = *reinterpret_cast<const device uint2*>(x + size_t(r) * size_t(K) + bn);
                const thread bfloat16_t* xb = reinterpret_cast<const thread bfloat16_t*>(&xv);
                acc[r] = metal::fma(float(xb[0]), w0, acc[r]);
                acc[r] = metal::fma(float(xb[1]), w1, acc[r]);
                acc[r] = metal::fma(float(xb[2]), w2, acc[r]);
                acc[r] = metal::fma(float(xb[3]), w3, acc[r]);
            }
            bn += BLOCK_K;
        }

        float sum_b = qwen4_lane_sum<CAP>(acc, lane);
        if (lane < uint(R)) {
            router_logits[size_t(lane) * size_t(N) + size_t(row)] = sum_b;
        }

        // Wave-balanced fold: row 0 (tg=0, sg=0) reuses `acc[CAP]` for `shared_gate_w` (0 tail TG!).
        if (row == 0u) {
            MLX_MTL_PRAGMA_UNROLL
            for (uint r = 0u; r < uint(CAP); ++r) {
                acc[r] = 0.0f;
            }
            uint bn_s = lane * TN;
            _Pragma("clang loop unroll_count(4)")
            for (uint i = 0u; i < uint(K) / BLOCK_K; ++i) {
                uint2 wv = *reinterpret_cast<const device uint2*>(shared_gate_w + bn_s);
                const thread bfloat16_t* wb = reinterpret_cast<const thread bfloat16_t*>(&wv);
                float w0 = float(wb[0]);
                float w1 = float(wb[1]);
                float w2 = float(wb[2]);
                float w3 = float(wb[3]);
                MLX_MTL_PRAGMA_UNROLL
                for (uint r = 0u; r < uint(R); ++r) {
                    uint2 xv = *reinterpret_cast<const device uint2*>(x + size_t(r) * size_t(K) + bn_s);
                    const thread bfloat16_t* xb = reinterpret_cast<const thread bfloat16_t*>(&xv);
                    acc[r] = metal::fma(float(xb[0]), w0, acc[r]);
                    acc[r] = metal::fma(float(xb[1]), w1, acc[r]);
                    acc[r] = metal::fma(float(xb[2]), w2, acc[r]);
                    acc[r] = metal::fma(float(xb[3]), w3, acc[r]);
                }
                bn_s += BLOCK_K;
            }
            float sum_sg = qwen4_lane_sum<CAP>(acc, lane);
            if (lane < uint(R)) {
                float sg_val;
                if (sum_sg >= 0.0f) {
                    float e = (sum_sg > 88.0f) ? 0.0f : metal::exp(-sum_sg);
                    sg_val = 1.0f / (1.0f + e);
                } else {
                    float e = (sum_sg < -88.0f) ? 0.0f : metal::exp(sum_sg);
                    sg_val = e / (1.0f + e);
                }
                s_gate[lane] = static_cast<SG_T>(sg_val);
            }
        }
    """
    return mx.fast.metal_kernel(
        name="qwen4_moe_smallb_router_sgate_gemv_wb128",
        input_names=["x", "router_w", "shared_gate_w"],
        output_names=["router_logits", "s_gate"],
        source=source,
        header=_LANE_SUM_HEADER,
        ensure_row_contiguous=True,
    )


def qwen4_moe_smallb_router_sgate_gemv(
    x_flat: mx.array,
    router_w: mx.array,
    shared_gate_w: mx.array,
    *,
    s_gate_dtype: mx.Dtype = mx.float32,
) -> Tuple[mx.array, mx.array]:
    """Wave-balanced 1-launch (128-TG for N=256) BF16 router + shared-gate GEMV for `1 <= B <= 16`.

    Reads each weight row ONCE across all `B` tokens, folds `shared_gate_w` onto `tg=0, sg=0`,
    and closes with `qwen4_lane_sum<8>` (`B <= 8`) or `qwen4_lane_sum<16>` (`9 <= B <= 16`).

    Args:
        x_flat: `(*batch, H)` input activations (`1 <= B <= 16`, `H % 128 == 0`, typically `H=2048`).
        router_w: `(N_experts, H)` BF16 router weights (typically `(256, 2048)`).
        shared_gate_w: `(1, H)` or `(H,)` BF16 shared expert gate weight.
        s_gate_dtype: output dtype for `s_gate` (default `mx.float32`, matches `model.py`).

    Returns:
        `(router_logits [B, N_experts] float32, s_gate [B, 1] s_gate_dtype)`.
    """
    h_dim = int(router_w.shape[-1])
    n_experts = int(router_w.shape[0])
    b = x_flat.size // h_dim
    assert 1 <= b <= 16, f"Expected 1 <= B <= 16, got B={b}"
    assert h_dim % 128 == 0 and h_dim > 0, f"Expected H % 128 == 0, got H={h_dim}"
    assert int(shared_gate_w.size) == h_dim, f"Expected shared_gate_w size {h_dim}, got {shared_gate_w.shape}"

    x_bf = x_flat.reshape(b, h_dim)
    if x_bf.dtype != mx.bfloat16:
        x_bf = x_bf.astype(mx.bfloat16)
    rw_bf = router_w if router_w.dtype == mx.bfloat16 else router_w.astype(mx.bfloat16)
    sgw_bf = shared_gate_w.reshape(h_dim)
    if sgw_bf.dtype != mx.bfloat16:
        sgw_bf = sgw_bf.astype(mx.bfloat16)

    cap = 8 if b <= 8 else 16
    grid_y = ((n_experts + 1) // 2) * 2  # Exact 256 -> 128 TGs for N=256!
    k = _get_smallb_router_sgate_gemv_kernel()
    router_logits, s_gate = k(
        inputs=[x_bf, rw_bf, sgw_bf],
        template=[("R", b), ("CAP", cap), ("K", h_dim), ("N", n_experts), ("SG_T", s_gate_dtype)],
        grid=(32, grid_y, 1),
        threadgroup=(32, 2, 1),
        output_shapes=[(b, n_experts), (b, 1)],
        output_dtypes=[mx.float32, s_gate_dtype],
    )
    return router_logits, s_gate


# ==============================================================================
# 2. Wave 2.1 / Wave 4 (K7): 1-TG Fused Softmax + Top-8 + Normalize + Small-B Bucketing (1 <= B <= 16)
# ==============================================================================


@functools.lru_cache(maxsize=None)
def _get_smallb_route_and_bucket_kernel():
    """1-TG (256 threads = 8 SGs, 384 B TG SRAM) fused softmax + top-8 + bucket for `1 <= B <= 16`."""
    source = r"""
        const uint tid = thread_position_in_threadgroup.x; // 0..255
        const uint sg = tid >> 5;                          // 0..7
        const uint lane = tid & 31u;                       // 0..31
        const uint n_tok = uint(router_logits_shape[0]);
        const uint total_pairs = n_tok * 8u;

        threadgroup uint16_t s_idx[128];    // 256 B (up to 16 * 8 pairs)
        threadgroup uint sg_slot_sums[8];   //  32 B
        threadgroup uint sg_slot_offs[8];   //  32 B
        threadgroup uint sg_row_sums[8];    //  32 B
        threadgroup uint sg_row_offs[8];    //  32 B

        // Phase 1: 2-pass register-only exact FP32 softmax + top-8 + optional norm for 1 <= n_tok <= 16.
        for (uint tok = sg; tok < n_tok; tok += 8u) {
            float lg[8];
            float lmax = -INFINITY;
            const size_t row_base = size_t(tok) * 256ul;
            MLX_MTL_PRAGMA_UNROLL
            for (uint i = 0u; i < 8u; ++i) {
                float v = float(router_logits[row_base + size_t(i * 32u + lane)]);
                lg[i] = v;
                lmax = max(lmax, v);
            }
            float gmax = metal::simd_max(lmax);
            float lsum = 0.0f;
            MLX_MTL_PRAGMA_UNROLL
            for (uint i = 0u; i < 8u; ++i) {
                float e = metal::exp(lg[i] - gmax);
                lg[i] = e;
                lsum += e;
            }
            float inv_sum = 1.0f / metal::simd_sum(lsum);
            MLX_MTL_PRAGMA_UNROLL
            for (uint i = 0u; i < 8u; ++i) {
                lg[i] *= inv_sum;
            }

            float w_sum = 0.0f;
            uint my_id = 0u;
            float my_val = 0.0f;
            uint used_small_mask = 0u;
            MLX_MTL_PRAGMA_UNROLL
            for (uint k = 0u; k < 8u; ++k) {
                float bv = -1.0f;
                uint bi = 0u;
                MLX_MTL_PRAGMA_UNROLL
                for (uint i = 0u; i < 8u; ++i) {
                    uint idx = i * 32u + lane;
                    if (metal::isfinite(lg[i]) && lg[i] > bv) {
                        bv = lg[i];
                        bi = idx;
                    }
                }
                float gbv = metal::simd_max(bv);
                uint winner;
                float w_val;
                if (metal::isfinite(gbv) && gbv >= 0.0f) {
                    uint cand = (bv == gbv) ? bi : 0xFFFFFFFFu;
                    winner = metal::simd_min(cand);
                    w_val = gbv;
                } else {
                    winner = k;
                    for (uint cand_e = 0u; cand_e < 8u; ++cand_e) {
                        if ((used_small_mask & (1u << cand_e)) == 0u) {
                            winner = cand_e;
                            break;
                        }
                    }
                    w_val = 0.0f;
                }
                if (winner < 8u) {
                    used_small_mask |= (1u << winner);
                }
                if (lane == k) {
                    my_id = winner;
                    my_val = w_val;
                }
                w_sum += w_val;
                if (k < 7u) {
                    MLX_MTL_PRAGMA_UNROLL
                    for (uint i = 0u; i < 8u; ++i) {
                        if (i * 32u + lane == winner) {
                            lg[i] = -2.0f;
                        }
                    }
                }
            }
            if (lane < 8u) {
                uint pair_idx = tok * 8u + lane;
                s_idx[pair_idx] = uint16_t(my_id);
                top_val[pair_idx] = NORM_TOPK ? ((w_sum > 0.0f) ? (my_val / w_sum) : 0.0f) : my_val;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Phase 2: Exact `qwen4_moe_smallb_bucket_256` over all 256 experts (1 thread/expert, up to 16 hits).
        uint8_t my_pairs[16];
        uint8_t my_toks[16];
        uint cnt = 0u;
        for (uint i = 0u; i < total_pairs; ++i) {
            if (uint(s_idx[i]) == tid && cnt < 16u) {
                my_pairs[cnt] = uint8_t(i);
                my_toks[cnt] = uint8_t(i >> 3);
                cnt += 1u;
            }
        }

        uint active = (cnt > 0u) ? 1u : 0u;
        uint slot_excl = metal::simd_prefix_exclusive_sum(active);
        uint slot_tot = metal::simd_sum(active);
        uint row_excl = metal::simd_prefix_exclusive_sum(cnt);
        uint row_tot = metal::simd_sum(cnt);
        if (lane == 0u) {
            sg_slot_sums[sg] = slot_tot;
            sg_row_sums[sg] = row_tot;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg == 0u) {
            uint sv = (lane < 8u) ? sg_slot_sums[lane] : 0u;
            uint so = metal::simd_prefix_exclusive_sum(sv);
            uint rv = (lane < 8u) ? sg_row_sums[lane] : 0u;
            uint ro = metal::simd_prefix_exclusive_sum(rv);
            if (lane < 8u) {
                sg_slot_offs[lane] = so;
                sg_row_offs[lane] = ro;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint slot = sg_slot_offs[sg] + slot_excl;
        uint row_off = sg_row_offs[sg] + row_excl;
        if (tid == 0u) {
            n_active_out[0] = sg_slot_offs[7] + sg_slot_sums[7];
        }
        if (active != 0u) {
            slot_e[slot] = uint16_t(tid);
            slot_off[slot] = uint16_t(row_off);
            slot_cnt[slot] = uint16_t(cnt);
            for (uint k = 0u; k < cnt; ++k) {
                uint r = row_off + k;
                sorted_tok[r] = my_toks[k];
                tok_row_map[my_pairs[k]] = uint8_t(r);
            }
        }
    """
    return mx.fast.metal_kernel(
        name="qwen4_moe_smallb_route_and_bucket_256_l16",
        input_names=["router_logits"],
        output_names=[
            "top_val",
            "n_active_out",
            "slot_e",
            "slot_off",
            "slot_cnt",
            "sorted_tok",
            "tok_row_map",
        ],
        source=source,
        ensure_row_contiguous=True,
    )


def qwen4_moe_smallb_route_and_bucket(
    router_logits: mx.array,
    norm_topk_prob: bool = True,
) -> Tuple[mx.array, mx.array, mx.array, mx.array, mx.array, mx.array, mx.array]:
    """1-TG fused FP32 softmax + top-8 + optional normalize + GPU expert bucketing for `1 <= B <= 16`.

    Args:
        router_logits: `(*batch, 256)` router logits (FP32, BF16, or FP16), `1 <= B <= 16`.
        norm_topk_prob: whether to normalize the top-8 routing probabilities to sum to 1.

    Returns:
        `(top_val [B, 8] float32, n_active_out [1] uint32, slot_e [B*8] uint16,
          slot_off [B*8] uint16, slot_cnt [B*8] uint16, sorted_tok [B*8] uint8,
          tok_row_map [B*8] uint8)`.
    """
    assert int(router_logits.shape[-1]) == 256, f"Expected 256 experts, got {router_logits.shape}"
    n_tok = router_logits.size // 256
    assert 1 <= n_tok <= 16, f"Expected 1 <= B <= 16, got B={n_tok}"
    p_rows = n_tok * 8
    max_slots = p_rows
    logits_2d = router_logits.reshape(n_tok, 256)
    k = _get_smallb_route_and_bucket_kernel()
    return k(
        inputs=[logits_2d],
        template=[("NORM_TOPK", bool(norm_topk_prob))],
        grid=(256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[
            (n_tok, 8),
            (1,),
            (max_slots,),
            (max_slots,),
            (max_slots,),
            (p_rows,),
            (p_rows,),
        ],
        output_dtypes=[
            mx.float32,
            mx.uint32,
            mx.uint16,
            mx.uint16,
            mx.uint16,
            mx.uint8,
            mx.uint8,
        ],
    )


# ==============================================================================
# 3. Wave 2.1 / Wave 4 (K7): Fused Small-B Combine + inv_Basis_2048 + HC Inject (1 <= B <= 16)
# ==============================================================================


@functools.lru_cache(maxsize=None)
def _get_smallb_combine_invbasis_kernel(with_hc_inject: bool, fp32_inject_mul: bool = False):
    """1-launch (`grid=(B*256, 1, 1)`, `tg=(256, 1, 1)`, 8.0 KB TG SRAM) combine + inv_Basis_2048 (+ HC inject)."""
    if with_hc_inject:
        if fp32_inject_mul:
            inj_lines = """
            hyper_out[h_base + 0ul * 2048ul + ulong(col)] = static_cast<T>(
                float(hyper_in[h_base + 0ul * 2048ul + ulong(col)]) + sub * iw0);
            hyper_out[h_base + 1ul * 2048ul + ulong(col)] = static_cast<T>(
                float(hyper_in[h_base + 1ul * 2048ul + ulong(col)]) + sub * iw1);
            hyper_out[h_base + 2ul * 2048ul + ulong(col)] = static_cast<T>(
                float(hyper_in[h_base + 2ul * 2048ul + ulong(col)]) + sub * iw2);
            hyper_out[h_base + 3ul * 2048ul + ulong(col)] = static_cast<T>(
                float(hyper_in[h_base + 3ul * 2048ul + ulong(col)]) + sub * iw3);"""
        else:
            inj_lines = """
            hyper_out[h_base + 0ul * 2048ul + ulong(col)] = static_cast<T>(
                float(hyper_in[h_base + 0ul * 2048ul + ulong(col)]) + float(static_cast<T>(sub * iw0)));
            hyper_out[h_base + 1ul * 2048ul + ulong(col)] = static_cast<T>(
                float(hyper_in[h_base + 1ul * 2048ul + ulong(col)]) + float(static_cast<T>(sub * iw1)));
            hyper_out[h_base + 2ul * 2048ul + ulong(col)] = static_cast<T>(
                float(hyper_in[h_base + 2ul * 2048ul + ulong(col)]) + float(static_cast<T>(sub * iw2)));
            hyper_out[h_base + 3ul * 2048ul + ulong(col)] = static_cast<T>(
                float(hyper_in[h_base + 3ul * 2048ul + ulong(col)]) + float(static_cast<T>(sub * iw3)));"""
        epilogue = f"""
        ulong h_base = ulong(tok) * 8192ul;
        ulong w_base = ulong(tok) * 4ul;
        float iw0 = float(inj_w[w_base + 0u]);
        float iw1 = float(inj_w[w_base + 1u]);
        float iw2 = float(inj_w[w_base + 2u]);
        float iw3 = float(inj_w[w_base + 3u]);
        MLX_MTL_PRAGMA_UNROLL
        for (uint s = 0u; s < 8u; ++s) {{
            uint col = s * 256u + tid;
            float sub = float(static_cast<T>(u[s] * {_INV_SQRT_2048:.9g}f * float(signs_h_left[col])));
            {inj_lines}
        }}
        """
        input_names = [
            "d_out",
            "tok_row_map",
            "top_val",
            "sh_down_rot",
            "s_gate",
            "signs_h_left",
            "hyper_in",
            "inj_w",
        ]
        output_names = ["hyper_out"]
        kname = (
            "qwen4_moe_smallb_combine_invbasis_hcinject_2048_fp32mul"
            if fp32_inject_mul
            else "qwen4_moe_smallb_combine_invbasis_hcinject_2048"
        )
    else:
        epilogue = f"""
        MLX_MTL_PRAGMA_UNROLL
        for (uint s = 0u; s < 8u; ++s) {{
            uint col = s * 256u + tid;
            sub_out[tok_2048 + ulong(col)] = static_cast<T>(u[s] * {_INV_SQRT_2048:.9g}f * float(signs_h_left[col]));
        }}
        """
        input_names = [
            "d_out",
            "tok_row_map",
            "top_val",
            "sh_down_rot",
            "s_gate",
            "signs_h_left",
        ]
        output_names = ["sub_out"]
        kname = "qwen4_moe_smallb_combine_invbasis_2048"

    source = f"""
        const uint tid = thread_position_in_threadgroup.x; // 0..255
        const uint sg = tid >> 5;                          // 0..7
        const uint lane = tid & 31u;                       // 0..31
        const uint tok = threadgroup_position_in_grid.x;   // 0..B-1

        threadgroup float smem[8][256]; // 8,192 B (8.0 KB) -> fits 2+ TGs/core on Apple G13

        const uint base_r = tok * 8u;
        uint rows[8];
        float wts[8];
        MLX_MTL_PRAGMA_UNROLL
        for (uint r = 0u; r < 8u; ++r) {{
            rows[r] = uint(tok_row_map[base_r + r]);
            wts[r] = float(top_val[base_r + r]);
        }}
        const float sg_val = float(s_gate[tok]);
        const ulong tok_2048 = ulong(tok) * 2048ul;

        // Stage 1: Canonical k=0..7 FP32 routed sum + shared expert combine + fwht_256
        float v[8];
        const uint block_off = sg * 256u;
        MLX_MTL_PRAGMA_UNROLL
        for (uint i = 0u; i < 8u; ++i) {{
            uint col = block_off + i * 32u + lane;
            float acc = 0.0f;
            MLX_MTL_PRAGMA_UNROLL
            for (uint r = 0u; r < 8u; ++r) {{
                acc = metal::fma(float(d_out[ulong(rows[r]) * 2048ul + ulong(col)]), wts[r], acc);
            }}
            v[i] = metal::fma(float(sh_down_rot[tok_2048 + ulong(col)]), sg_val, acc);
        }}
        fwht_256_unscaled(v, lane);
        MLX_MTL_PRAGMA_UNROLL
        for (uint i = 0u; i < 8u; ++i) {{
            smem[sg][i * 32u + lane] = v[i];
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Stage 2: fwht_8 in registers + inv_Basis_2048 scale/signs (+ optional 4-stream HC inject)
        float u[8];
        MLX_MTL_PRAGMA_UNROLL
        for (uint s = 0u; s < 8u; ++s) {{
            u[s] = smem[s][tid];
        }}
        fwht_8_in_reg(u);
        {epilogue}
    """
    return mx.fast.metal_kernel(
        name=kname,
        input_names=input_names,
        output_names=output_names,
        source=source,
        header=_FWHT_POW2_HEADER,
        ensure_row_contiguous=True,
    )


def qwen4_moe_smallb_combine_invbasis_hcinject(
    d_out: mx.array,
    tok_row_map: mx.array,
    top_val: mx.array,
    sh_down_rot: mx.array,
    s_gate: mx.array,
    signs_h_left: mx.array,
    hyper_in: mx.array,
    inj_w: mx.array,
    *,
    fp32_inject_mul: bool = False,
) -> mx.array:
    """1-launch small-batch MoE combine + `inv_Basis_2048` + 4-stream HC residual inject (`1 <= B <= 16`, 8.0 KB TG SRAM).

    Args:
        d_out: `(B*8, 2048)` FP32 routed down outputs (before `reduce_k8`).
        tok_row_map: `(B*8,)` `uint8`/`uint32` mapping `(b*8 + k) -> sorted row` in `d_out`.
        top_val: `(B, 8)` or `(B*8,)` FP32 routing weights.
        sh_down_rot: `(B, 2048)` FP32 shared expert down output in rotated space.
        s_gate: `(B, 1)` or `(B,)` scalar shared expert sigmoid gate.
        signs_h_left: `(2048,)` FP32 inverse basis signs.
        hyper_in: `(*batch, 8192)` HyperConnection 4-stream state (typically BF16).
        inj_w: `(*batch, 4)` HyperConnection injection weights.
        fp32_inject_mul: When `True`, computes `T(hyper_in + sub * inj_w)` in FP32 without
            intermediate BF16 rounding on `sub * inj_w`, matching `megakernel.py` bit-for-bit
            (default `False` to preserve legacy MLX unfused HC test expectations).

    Returns:
        `hyper_out` with exact shape & dtype of `hyper_in`.
    """
    orig_shape = hyper_in.shape
    out_dtype = hyper_in.dtype
    b = hyper_in.size // 8192
    assert 1 <= b <= 16 and int(orig_shape[-1]) == 8192, f"Expected 1 <= B <= 16 and D=8192, got {orig_shape}"
    p_rows = b * 8
    assert int(d_out.shape[0]) == p_rows and int(d_out.shape[1]) == 2048

    d_f32 = d_out if d_out.dtype == mx.float32 else d_out.astype(mx.float32)
    tv_f32 = top_val.reshape(p_rows)
    if tv_f32.dtype != mx.float32:
        tv_f32 = tv_f32.astype(mx.float32)
    sh_f32 = sh_down_rot.reshape(b, 2048)
    if sh_f32.dtype != mx.float32:
        sh_f32 = sh_f32.astype(mx.float32)
    sg_f32 = s_gate.reshape(b)
    if sg_f32.dtype != mx.float32:
        sg_f32 = sg_f32.astype(mx.float32)
    h_2d = hyper_in.reshape(b, 8192)
    iw_2d = inj_w.reshape(b, 4)
    if iw_2d.dtype != out_dtype:
        iw_2d = iw_2d.astype(out_dtype)

    k = _get_smallb_combine_invbasis_kernel(with_hc_inject=True, fp32_inject_mul=bool(fp32_inject_mul))
    out = k(
        inputs=[d_f32, tok_row_map.reshape(p_rows), tv_f32, sh_f32, sg_f32, signs_h_left, h_2d, iw_2d],
        template=[("T", out_dtype)],
        grid=(b * 256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(b, 8192)],
        output_dtypes=[out_dtype],
    )[0]
    return out.reshape(orig_shape)


def qwen4_moe_smallb_combine_invbasis(
    d_out: mx.array,
    tok_row_map: mx.array,
    top_val: mx.array,
    sh_down_rot: mx.array,
    s_gate: mx.array,
    signs_h_left: mx.array,
    *,
    out_dtype: mx.Dtype = mx.bfloat16,
) -> mx.array:
    """1-launch small-batch MoE combine + `inv_Basis_2048` returning `sub_out [B, 2048]` (`1 <= B <= 16`, 8.0 KB TG SRAM)."""
    b = sh_down_rot.size // 2048
    assert 1 <= b <= 16 and int(sh_down_rot.shape[-1]) == 2048, f"Expected 1 <= B <= 16 and H=2048, got {sh_down_rot.shape}"
    p_rows = b * 8
    assert int(d_out.shape[0]) == p_rows and int(d_out.shape[1]) == 2048

    d_f32 = d_out if d_out.dtype == mx.float32 else d_out.astype(mx.float32)
    tv_f32 = top_val.reshape(p_rows)
    if tv_f32.dtype != mx.float32:
        tv_f32 = tv_f32.astype(mx.float32)
    sh_f32 = sh_down_rot.reshape(b, 2048)
    if sh_f32.dtype != mx.float32:
        sh_f32 = sh_f32.astype(mx.float32)
    sg_f32 = s_gate.reshape(b)
    if sg_f32.dtype != mx.float32:
        sg_f32 = sg_f32.astype(mx.float32)

    k = _get_smallb_combine_invbasis_kernel(with_hc_inject=False)
    out = k(
        inputs=[d_f32, tok_row_map.reshape(p_rows), tv_f32, sh_f32, sg_f32, signs_h_left],
        template=[("T", out_dtype)],
        grid=(b * 256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(b, 2048)],
        output_dtypes=[out_dtype],
    )[0]
    return out


# ==============================================================================
# 4. Wave 3.2: 1-SG/Row Prefill Softmax + Top-K (0 B TG SRAM, 0 Barriers)
# ==============================================================================


@functools.lru_cache(maxsize=None)
def _get_prefill_softmax_topk_kernel():
    """1-SG/row (`tg=(32, 4, 1)`, 0 B TG SRAM, 0 barriers) exact FP32 softmax + top-K for 256 experts."""
    source = r"""
        const uint row = thread_position_in_grid.y;
        const uint n_tok = uint(router_logits_shape[0]);
        if (row >= n_tok) {
            return;
        }
        const uint lane = thread_position_in_threadgroup.x; // 0..31
        const size_t row_base = size_t(row) * 256ul;

        float lg[8];
        float lmax = -INFINITY;
        MLX_MTL_PRAGMA_UNROLL
        for (uint i = 0u; i < 8u; ++i) {
            float v = float(router_logits[row_base + size_t(i * 32u + lane)]);
            lg[i] = v;
            lmax = max(lmax, v);
        }
        float gmax = metal::simd_max(lmax);
        float lsum = 0.0f;
        MLX_MTL_PRAGMA_UNROLL
        for (uint i = 0u; i < 8u; ++i) {
            float e = metal::exp(lg[i] - gmax);
            lg[i] = e;
            lsum += e;
        }
        float inv_sum = 1.0f / metal::simd_sum(lsum);
        MLX_MTL_PRAGMA_UNROLL
        for (uint i = 0u; i < 8u; ++i) {
            lg[i] *= inv_sum;
        }

        float w_sum = 0.0f;
        int my_id = 0;
        float my_val = 0.0f;
        uint used_small_mask = 0u;
        MLX_MTL_PRAGMA_UNROLL
        for (uint k = 0u; k < uint(TOP_K); ++k) {
            float bv = -1.0f;
            uint bi = 0u;
            MLX_MTL_PRAGMA_UNROLL
            for (uint i = 0u; i < 8u; ++i) {
                uint idx = i * 32u + lane;
                if (metal::isfinite(lg[i]) && lg[i] > bv) {
                    bv = lg[i];
                    bi = idx;
                }
            }
            float gbv = metal::simd_max(bv);
            uint winner;
            float w_val;
            if (metal::isfinite(gbv) && gbv >= 0.0f) {
                uint cand = (bv == gbv) ? bi : 0xFFFFFFFFu;
                winner = metal::simd_min(cand);
                w_val = gbv;
            } else {
                winner = k;
                for (uint cand_e = 0u; cand_e < uint(TOP_K); ++cand_e) {
                    if ((used_small_mask & (1u << cand_e)) == 0u) {
                        winner = cand_e;
                        break;
                    }
                }
                w_val = 0.0f;
            }
            if (winner < uint(TOP_K)) {
                used_small_mask |= (1u << winner);
            }
            if (lane == k) {
                my_id = int(winner);
                my_val = w_val;
            }
            w_sum += w_val;
            if (k + 1u < uint(TOP_K)) {
                MLX_MTL_PRAGMA_UNROLL
                for (uint i = 0u; i < 8u; ++i) {
                    if (i * 32u + lane == winner) {
                        lg[i] = -2.0f;
                    }
                }
            }
        }
        if (lane < uint(TOP_K)) {
            size_t dst = size_t(row) * size_t(TOP_K) + size_t(lane);
            top_idx[dst] = my_id;
            top_val[dst] = NORM_TOPK ? ((w_sum > 0.0f) ? (my_val / w_sum) : 0.0f) : my_val;
        }
    """
    return mx.fast.metal_kernel(
        name="qwen4_moe_prefill_softmax_topk_256_sg",
        input_names=["router_logits"],
        output_names=["top_idx", "top_val"],
        source=source,
        ensure_row_contiguous=True,
    )


def qwen4_moe_prefill_softmax_topk(
    router_logits: mx.array,
    top_k: int = 8,
    norm_topk_prob: bool = True,
) -> Tuple[mx.array, mx.array]:
    """1-SG/row zero-barrier exact FP32 softmax + top-K + optional normalization for 256 experts.

    Replaces 6 unfused MLX ops (`astype`, `softmax`, `neg`, `argpartition`, `take_along_axis`, `sum/div`)
    with 1 Metal launch (0 B TG SRAM, 0 barriers).

    Args:
        router_logits: `(*batch, 256)` BF16/FP16/FP32 router logits (`N_tok >= 1`).
        top_k: number of experts per token (`1 <= top_k <= 8`).
        norm_topk_prob: normalize top-K probabilities to sum to 1.

    Returns:
        `(top_idx [..., top_k] int32, top_val [..., top_k] float32)`.
    """
    assert int(router_logits.shape[-1]) == 256, f"Expected 256 experts, got {router_logits.shape}"
    assert 1 <= int(top_k) <= 8, f"Expected 1 <= top_k <= 8, got {top_k}"
    orig_shape = router_logits.shape
    n_tok = router_logits.size // 256
    assert n_tok >= 1, "Expected N_tok >= 1"

    logits_2d = router_logits.reshape(n_tok, 256)
    grid_y = ((n_tok + 3) // 4) * 4
    k = _get_prefill_softmax_topk_kernel()
    top_idx, top_val = k(
        inputs=[logits_2d],
        template=[("TOP_K", int(top_k)), ("NORM_TOPK", bool(norm_topk_prob))],
        grid=(32, grid_y, 1),
        threadgroup=(32, 4, 1),
        output_shapes=[(n_tok, int(top_k)), (n_tok, int(top_k))],
        output_dtypes=[mx.int32, mx.float32],
    )
    out_shape = (*orig_shape[:-1], int(top_k))
    return top_idx.reshape(out_shape), top_val.reshape(out_shape)


# ==============================================================================
# 5. Wave 3.2: 1-TG Zero-Atomic Stable Counting Sort + Var-Tile Builder (8.2 KB TG)
# ==============================================================================


@functools.lru_cache(maxsize=None)
def _get_prefill_counting_sort_tiles_kernel():
    """1-TG (512 threads = 16 SGs, 8.2 KB TG SRAM) stable counting sort + BM=32/BM=16 var-tile builder.

    For `P = N_tok * EFF_TOP_K < 65536` (`N_tok <= 8191`, `EFF_TOP_K in 1..8`, `E = 256`).
    Replaces `mx.argsort` + `cquant_moe_prefill_prepare_perm` + `cquant_moe_prefill_build_var_tiles`.
    """
    source = r"""
        constexpr uint E = 256u;
        constexpr uint CHUNKS = 16u;
        const uint tid = thread_position_in_threadgroup.x; // 0..511
        const uint sg = tid >> 5;                          // 0..15 (chunk id)
        const uint lane = tid & 31u;                       // 0..31
        const uint n_tok = uint(top_idx_shape[0]);
        const uint per = (n_tok + CHUNKS - 1u) / CHUNKS;
        const uint t0 = min(n_tok, sg * per);
        const uint t1 = min(n_tok, t0 + per);

        threadgroup ushort base[CHUNKS * E]; // 8,192 B (8.0 KB)
        threadgroup uint sg_rows[8];         //    32 B
        threadgroup uint sg_s32[8];          //    32 B
        threadgroup uint sg_s16[8];          //    32 B
        threadgroup uint sg_o_rows[8];       //    32 B
        threadgroup uint sg_o32[8];          //    32 B
        threadgroup uint sg_o16[8];          //    32 B

        // Zero per-chunk histograms
        for (uint i = tid; i < CHUNKS * E; i += 512u) {
            base[i] = ushort(0);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Phase A: Per-chunk counting (0 atomics; each token's EFF_TOP_K experts are distinct).
        for (uint t = t0; t < t1; ++t) {
            if (lane < uint(EFF_TOP_K)) {
                uint e = uint(top_idx[size_t(t) * size_t(EFF_TOP_K) + size_t(lane)]);
                if (e < E) {
                    base[sg * E + e] += ushort(1);
                }
            }
            metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Phase B: Threads 0..255 (sg 0..7) sum 16 chunks & prefix-sum rows, BM=32 tiles, BM=16 tiles.
        uint total = 0u;
        uint full32 = 0u;
        uint rem = 0u;
        uint n32 = 0u;
        uint n16 = 0u;
        uint e_row = 0u;
        uint e32 = 0u;
        uint e16 = 0u;

        if (sg < 8u) {
            MLX_MTL_PRAGMA_UNROLL
            for (uint c = 0u; c < CHUNKS; ++c) {
                total += uint(base[c * E + tid]);
            }
            full32 = total >> 5;
            rem = total & 31u;
            n32 = full32 + ((rem > 16u) ? 1u : 0u);
            n16 = ((rem > 0u) && (rem <= 16u)) ? 1u : 0u;

            e_row = metal::simd_prefix_exclusive_sum(total);
            uint s_row = metal::simd_sum(total);
            e32 = metal::simd_prefix_exclusive_sum(n32);
            uint s32 = metal::simd_sum(n32);
            e16 = metal::simd_prefix_exclusive_sum(n16);
            uint s16 = metal::simd_sum(n16);

            if (lane == 0u) {
                sg_rows[sg] = s_row;
                sg_s32[sg] = s32;
                sg_s16[sg] = s16;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg == 0u) {
            uint vr = (lane < 8u) ? sg_rows[lane] : 0u;
            uint orow = metal::simd_prefix_exclusive_sum(vr);
            uint v32 = (lane < 8u) ? sg_s32[lane] : 0u;
            uint o32 = metal::simd_prefix_exclusive_sum(v32);
            uint v16 = (lane < 8u) ? sg_s16[lane] : 0u;
            uint o16 = metal::simd_prefix_exclusive_sum(v16);
            if (lane < 8u) {
                sg_o_rows[lane] = orow;
                sg_o32[lane] = o32;
                sg_o16[lane] = o16;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg < 8u) {
            uint total_32 = sg_o32[7] + sg_s32[7];
            uint total_16 = sg_o16[7] + sg_s16[7];
            if (tid == 0u) {
                n_tiles_out[0] = total_32;
                n_tiles_out[1] = total_16;
            }
            uint lo = sg_o_rows[sg] + e_row;
            uint running = lo;
            MLX_MTL_PRAGMA_UNROLL
            for (uint c = 0u; c < CHUNKS; ++c) {
                uint v = uint(base[c * E + tid]);
                base[c * E + tid] = ushort(running);
                running += v;
            }

            // Write BM=32 tiles into [0 .. total_32)
            uint base32 = sg_o32[sg] + e32;
            for (uint j = 0u; j < n32; ++j) {
                uint off = lo + (j << 5);
                uint left = total - (j << 5);
                tile_e[base32 + j] = uint16_t(tid);
                tile_off[base32 + j] = off;
                tile_len[base32 + j] = uint16_t((left < 32u) ? left : 32u);
            }
            // Write BM=16 tail tiles into [total_32 .. total_32 + total_16)
            if (n16 != 0u) {
                uint idx16 = total_32 + sg_o16[sg] + e16;
                tile_e[idx16] = uint16_t(tid);
                tile_off[idx16] = lo + (full32 << 5);
                tile_len[idx16] = uint16_t(rem);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Phase C: Stable scatter in token order -> `sorted_tok[pos] = t`, `inv_order[t*K + lane] = pos`.
        for (uint t = t0; t < t1; ++t) {
            if (lane < uint(EFF_TOP_K)) {
                uint i = t * uint(EFF_TOP_K) + lane;
                uint e = uint(top_idx[i]);
                if (e < E) {
                    uint pos = uint(base[sg * E + e]);
                    base[sg * E + e] = ushort(pos + 1u);
                    sorted_tok[pos] = t;
                    inv_order[i] = pos;
                }
            }
            metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
        }
    """
    return mx.fast.metal_kernel(
        name="qwen4_moe_prefill_counting_sort_tiles_256",
        input_names=["top_idx"],
        output_names=["sorted_tok", "inv_order", "n_tiles_out", "tile_e", "tile_off", "tile_len"],
        source=source,
        ensure_row_contiguous=True,
    )


def qwen4_moe_prefill_counting_sort_tiles(
    top_idx: mx.array,
    num_experts: int = 256,
) -> Tuple[mx.array, mx.array, mx.array, mx.array, mx.array, mx.array, int]:
    """1-TG zero-atomic stable counting sort + two-class (`BM=32`/`BM=16`) tile builder.

    Replaces `mx.argsort` + `cquant_moe_prefill_prepare_perm` + `cquant_moe_prefill_build_var_tiles`
    (4-5 GPU launches -> 1 launch, 8.2 KB TG SRAM) for `P = N_tok * K < 65536`, `K in 1..8`, `E = 256`.

    Args:
        top_idx: `(N_tok, K)` integer array of distinct expert IDs per token (`0 <= e < 256`).
        num_experts: must be `256`.

    Returns:
        `(sorted_tok [P] uint32, inv_order [P] uint32, n_tiles_buf [2] uint32,
          tile_e [max_tiles] uint16, tile_off [max_tiles] uint32,
          tile_len [max_tiles] uint16, max_tiles int)`.
    """
    assert int(num_experts) == 256, f"Counting sort requires num_experts=256, got {num_experts}"
    assert top_idx.ndim == 2, f"Expected 2D top_idx (N_tok, K), got {top_idx.shape}"
    n_tok = int(top_idx.shape[0])
    eff_top_k = int(top_idx.shape[1])
    p_rows = n_tok * eff_top_k
    assert 1 <= eff_top_k <= 8, f"Expected 1 <= K <= 8, got {eff_top_k}"
    assert 0 < p_rows < 65536, f"Expected 0 < P = N_tok * K < 65536, got {p_rows}"

    max_tiles = max(1, min(p_rows, min(num_experts, p_rows) + (p_rows // 32)))
    k = _get_prefill_counting_sort_tiles_kernel()
    sorted_tok, inv_order, n_tiles_buf, tile_e, tile_off, tile_len = k(
        inputs=[top_idx],
        template=[("EFF_TOP_K", eff_top_k)],
        grid=(512, 1, 1),
        threadgroup=(512, 1, 1),
        output_shapes=[
            (p_rows,),
            (p_rows,),
            (2,),
            (max_tiles,),
            (max_tiles,),
            (max_tiles,),
        ],
        output_dtypes=[
            mx.uint32,
            mx.uint32,
            mx.uint32,
            mx.uint16,
            mx.uint32,
            mx.uint16,
        ],
    )
    return sorted_tok, inv_order, n_tiles_buf, tile_e, tile_off, tile_len, max_tiles


# ==============================================================================
# 6. Wave 5.1: Opt-In SLC Weight-Warming Touch Kernel (32 B TG SRAM)
# ==============================================================================


@functools.lru_cache(maxsize=None)
def _get_slc_touch_kernel(has_start_anchor: bool):
    """16 TGs x 256 threads SLC cache-line warmer XORing 1 `uint32` per 128-byte line into a 1-element sink."""
    anchor_ref = "\n        (void)start_anchor;" if has_start_anchor else ""
    source = (
        r"""
        const uint threads = threads_per_grid.x;
        const uint gid = thread_position_in_grid.x;
        const uint tid = thread_position_in_threadgroup.x;
        const uint sg = tid >> 5;
        const uint lane = tid & 31u;
        const uint tg_id = threadgroup_position_in_grid.x;"""
        + anchor_ref
        + r"""

        const device uint* words = reinterpret_cast<const device uint*>(weight_buf);
        uint folded = 0u;
        for (uint line = gid; line < uint(N_LINES); line += threads) {
            folded ^= words[size_t(line) * 32ul];
        }
        // Butterfly XOR across 32 lanes (portable across all Metal versions)
        folded ^= metal::simd_shuffle_xor(folded, ushort(16));
        folded ^= metal::simd_shuffle_xor(folded, ushort(8));
        folded ^= metal::simd_shuffle_xor(folded, ushort(4));
        folded ^= metal::simd_shuffle_xor(folded, ushort(2));
        folded ^= metal::simd_shuffle_xor(folded, ushort(1));

        threadgroup uint tg_x[8]; // 32 B
        if (lane == 0u) {
            tg_x[sg] = folded;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0u) {
            uint tot = tg_x[0] ^ tg_x[1] ^ tg_x[2] ^ tg_x[3]
                     ^ tg_x[4] ^ tg_x[5] ^ tg_x[6] ^ tg_x[7];
            // Data-dependent branch prevents dead-code elimination on tg_id > 0
            // while avoiding cross-TG write contention on the 1-element sink.
            if (tg_id == 0u || tot == 0xDEADBEEFu) {
                sink[0] = tot;
            }
        }
    """
    )
    inputs = ["weight_buf", "start_anchor"] if has_start_anchor else ["weight_buf"]
    name = "qwen4_slc_touch_16x256_anchored" if has_start_anchor else "qwen4_slc_touch_16x256"
    return mx.fast.metal_kernel(
        name=name,
        input_names=inputs,
        output_names=["sink"],
        source=source,
        ensure_row_contiguous=True,
    )


def qwen4_slc_touch(
    weight_buf: mx.array,
    dep_anchor: mx.array,
    max_kb: int = 4096,
    *,
    start_anchor: Optional[mx.array] = None,
) -> mx.array:
    """Warm up to `max_kb` KiB of `weight_buf` into Apple SLC, chained onto `dep_anchor` via `mx.depends`.

    No arithmetic or modification to `dep_anchor`: returns an array bit-identical to `dep_anchor`
    whose graph dependency ensures the SLC touch executes before consumers of the returned tensor.

    Args:
        weight_buf: contiguous weight buffer (any dtype; reads 1 `uint32` per 128-byte line).
        dep_anchor: activation tensor whose consumer should wait on the touch.
        max_kb: maximum KiB of `weight_buf` to touch (default `4096` = 4 MiB).
        start_anchor: optional earlier tensor that gates when the touch launch may start.

    Returns:
        `dep_anchor` with graph dependency on the touch sink.
    """
    max_bytes = max(0, int(max_kb)) * 1024
    n_lines = min(max_bytes, int(weight_buf.nbytes)) // 128
    if n_lines <= 0:
        return dep_anchor
    n_threads = 16 * 256  # 16 TGs x 256 threads
    if start_anchor is not None:
        k = _get_slc_touch_kernel(has_start_anchor=True)
        sink = k(
            inputs=[weight_buf, start_anchor],
            template=[("N_LINES", int(n_lines))],
            grid=(n_threads, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(1,)],
            output_dtypes=[mx.uint32],
        )[0]
    else:
        k = _get_slc_touch_kernel(has_start_anchor=False)
        sink = k(
            inputs=[weight_buf],
            template=[("N_LINES", int(n_lines))],
            grid=(n_threads, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(1,)],
            output_dtypes=[mx.uint32],
        )[0]
    out = mx.depends(dep_anchor, [sink])
    return out[0] if isinstance(out, (list, tuple)) else out


__all__ = [
    "qwen4_verify_moe_fused_route_enabled",
    "qwen4_verify_moe_fused_combine_enabled",
    "qwen4_prefill_fast_route_enabled",
    "qwen4_prefill_count_sort_enabled",
    "qwen4_slc_warm_enabled",
    "qwen4_moe_smallb_router_sgate_gemv",
    "qwen4_moe_smallb_route_and_bucket",
    "qwen4_moe_smallb_combine_invbasis_hcinject",
    "qwen4_moe_smallb_combine_invbasis",
    "qwen4_moe_prefill_softmax_topk",
    "qwen4_moe_prefill_counting_sort_tiles",
    "qwen4_slc_touch",
]
