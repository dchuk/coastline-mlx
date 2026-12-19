"""Full 40-Layer Coastline Qwen4-35B-A3B 2.41-bit MLX Runtime.

Hybrid 40-layer architecture:
  - 30 GatedDeltaNet linear-attention layers + 10 QSA full-attention layers
  - 4-stream rank-256 HyperConnections (81 total: 40 attn + 40 mlp + 1 final mixer)
  - Layer-2 PLE / 4-bit Engram table (zero-copy Metal mmap or low-RAM CPU mmap)
  - 256-expert top-8 MoE + shared expert with persistent 80-TG megakernel decode
"""

from __future__ import annotations

import ctypes
import fcntl
import functools
import gc
import inspect
import json
import math
import os
import queue
import sys
import threading
import time
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple, Union

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx_lm.models.base import create_attention_mask
from mlx_lm.models.cache import ArraysCache, KVCache
from mlx_lm.models.gated_delta import gated_delta_kernel, gated_delta_update

from coastline_mlx.kernels.fused import (
    fused_gated_delta_with_snapshots,
    fused_gdn_pre_delta_decode,
    fused_gdn_pre_delta_multi,
    fused_qknorm_rope_decode,
    fused_qknorm_rope_multi,
)
from coastline_mlx.kernels.gdn_prefill_opt import (
    fused_gdn_norm_sigmoid_rht4096_multi,
    fused_gdn_packed_window_verify,
    fused_gdn_prefill_prework_slide4,
    fused_gdn_prefill_prework_slide4_tree,
    fused_gdn_prompt_delta_xor,
    gdn_norm_rht_multi_enabled,
    gdn_packed_window_verify_enabled,
    gdn_prefill_prework_enabled,
    gdn_prompt_delta_xor_enabled,
    gdn_verify_no_state_write_enabled,
    get_shared_cold_zero_gdn_states,
)
from coastline_mlx.kernels.gdn_wy_prefill import (
    can_use_gdn_wy_prefill,
    gated_delta_wy_prefill,
)
from coastline_mlx.kernels.parallel_argmax import (
    parallel_argmax,
    parallel_argmax_top2,
    qwen4_valid_vocab,
)
from coastline_mlx.kernels.transforms import (
    BACKBONE_LEFT_SEED,
    BACKBONE_RIGHT_SEED,
    BACKBONE_SEED,
    EMBED_SEED,
    LM_HEAD_SEED,
)
from coastline_mlx.qwen4.fused import (
    flush_qwen4_cache_deferred,
    flush_qwen4_gdn_layer,
    fused_gdn_norm_sigmoid_rht4096,
    fused_hc_epilogue_rht8192_mix,
    fused_hc_mid_rht256_silu_rht256,
    fused_hc_prologue_8192,
    fused_hc_residual_inject_8192,
    fused_qsa_gate_rht4096,
    qwen4_gdn_rollback_layer,
    qwen4_gdn_step_or_deferred,
    set_qwen4_gdn_ssm_state,
)
from coastline_mlx._device import resolve_g13_bool_flag
from coastline_mlx.qwen4.gemv import (
    _safe_fp16_cast,
    build_paired_lut_200,
    build_paired_lut_300,
    cquant_dual_gemv_300_soa,
    cquant_gemm_small_b_soa,
    cquant_linear_rot,
    cquant_lm_head_argmax_top2_soa,
    cquant_moe_indexed_down_2d_soa,
    cquant_moe_indexed_down_reduce_soa,
    cquant_moe_indexed_gate_up_soa,
    cquant_moe_prefill_sgmm8_down_soa,
    cquant_moe_prefill_sgmm8_gate_up_soa,
    cquant_moe_prefill_small_reg_down_soa,
    cquant_moe_prefill_small_reg_gate_up_soa,
    cquant_moe_small_b_gpu_soa,
    fused_hc_double_inject_prologue_8192,
    fused_hc_epilogue_rht8192_mix_small_b,
    fused_hc_mid_rht256_silu_rht256_small_b,
    fused_hc_mid_rht256_silu_rht256_splitk_small_b,
    fused_hc_prologue_8192_small_b,
    fused_hc_residual_inject_8192_small_b,
    fused_moe_router_topk8,
    qwen4_fp16_prefill_enabled,
    qwen4_fused_lm_head_argmax_enabled,
    qwen4_hc_prefill_fused_enabled,
    qwen4_hc_small_b_enabled,
    verify_fp32_parity_enabled,
)
from coastline_mlx.qwen4.moe_opt_kernels import (
    qwen4_moe_prefill_softmax_topk,
    qwen4_moe_smallb_combine_invbasis,
    qwen4_moe_smallb_combine_invbasis_hcinject,
    qwen4_moe_smallb_route_and_bucket,
    qwen4_moe_smallb_router_sgate_gemv,
    qwen4_prefill_fast_route_enabled,
    qwen4_slc_touch,
    qwen4_slc_warm_enabled,
    qwen4_verify_moe_fused_combine_enabled,
    qwen4_verify_moe_fused_route_enabled,
)
from coastline_mlx.qwen4.ple_kernels import (
    can_use_ngram_ids_gpu_all_t,
    can_use_ple_conv_all_t,
    can_use_ple_mix_all_t,
    fused_ngram_ids_gpu_all_t,
    fused_ple_conv_all_t,
    fused_ple_conv_tree,
    fused_ple_mix_all_t,
    gpu_ngram_all_t_enabled,
    ple_all_t_enabled,
    ple_mix_metal_enabled,
    reconstruct_ple_conv_state_tree,
)
from coastline_mlx.qwen4.prefill_mma import (
    cquant_moe_prefill_mma_soa,
    cquant_prefill_mma_soa,
    qwen4_fused_moe_mma_enabled,
    qwen4_fused_prefill_mma_enabled,
)
from coastline_mlx.qwen4.qsa_kernels import (
    qwen4_causal_softmax_prefill_enabled,
    qwen4_causal_softmax_prefill_sdpa,
    qwen4_direct_vector_sdpa,
    qwen4_direct_vector_sdpa_enabled,
    qwen4_qsa_compact_kv_rows,
    qwen4_qsa_dense_gqa8_attention,
    qwen4_qsa_fast_indexer_enabled,
    qwen4_qsa_gqa8_attn_enabled,
    qwen4_qsa_index_query_norm_rope,
    qwen4_qsa_indexer_select,
    qwen4_qsa_parallel_decode_enabled,
    qwen4_qsa_pool_aligned,
    qwen4_qsa_sparse_decode_parallel,
    qwen4_qsa_sparse_prefill_split,
    qwen4_qsa_sparse_split_enabled,
)
from coastline_mlx.reclaim import get_metal_working_set_bytes
from coastline_mlx.qwen4.basis import (
    PowerOf2BasisMLX,
    fused_moe_rht512_swiglu_rht512,
    get_qwen4_basis,
)
from coastline_mlx.qwen4.megakernel import (
    fused_gated_delta_t1_f4,
    fused_gdn_ab_gates_t1,
    fused_gdn_pre_delta_noab_t1,
    fused_hc_down_intratg_300,
    fused_hc_epilogue_rht8192_basis2048,
    fused_hc_inject_weights_8192,
    fused_hc_mid_up_300,
    fused_inv_basis2048_hc_inject,
    fused_inv_basis2048_inject_hc_prologue,
    fused_ple_gate_conv_t1,
    moe_9slot,
    moe_9slot_split_v2,
    resolve_moe_kernel_mode,
)
from coastline_mlx.qwen4.tq4 import (
    TQ4KVCache,
    _sdpa_prefill_maybe_fused,
    qwen4_qsa_force_fused_enabled,
    tq4_exact_cold_parity_enabled,
    tq4_mma_prefill_enabled,
    tq4_packed_prefill_enabled,
    tq4_unpack,
)
from coastline_mlx.qwen4.decode import (
    embed_lookup_cquant_200_mlx,
    q4_0_engram_gather_mlx,
    repack_lane_soa_mlx,
    resolve_qwen4_opt_flag,
    unpack_cquant_to_dense_mlx,
    unpack_soa_experts_batch_to_dense_mlx,
    unpack_soa_to_dense_mlx,
)


# ==============================================================================
# 1. Configuration
# ==============================================================================


@dataclass
class CoastlineQwen4Config:
    vocab_size: int = 248320
    hidden_size: int = 2048
    num_hidden_layers: int = 40
    full_attention_interval: int = 4
    rms_norm_eps: float = 1e-6

    # HyperConnections
    hc_count: int = 4
    hc_lowrank: int = 256

    # MoE
    num_experts: int = 256
    num_experts_per_tok: int = 8
    moe_intermediate_size: int = 512
    shared_expert_intermediate_size: int = 512
    norm_topk_prob: bool = True

    # QSA Full Attention
    num_attention_heads: int = 16
    num_key_value_heads: int = 2
    head_dim: int = 256
    rope_theta: float = 10_000_000.0
    partial_rotary_factor: float = 0.25
    indexer_n_heads: int = 4
    indexer_kv_heads: int = 1
    indexer_head_dim: int = 128
    indexer_budget: int = 2048
    indexer_compress_ratio: int = 4

    # Linear Attention (GatedDeltaNet)
    linear_num_key_heads: int = 16
    linear_key_head_dim: int = 128
    linear_num_value_heads: int = 32
    linear_value_head_dim: int = 128
    linear_conv_kernel_dim: int = 4
    output_gate_type: str = "sigmoid"

    # PLE / Engram
    ple_layer_ids: Tuple[int, ...] = (2,)
    ple_embed_dim: int = 2048
    ple_conv_kernel_size: int = 4
    ngram_size: int = 3
    heads_per_ngram: int = 8
    ngram_vocab_size_base: int = 10_000_000

    layer_types: Optional[List[str]] = None
    max_position_embeddings: int = 1048576
    bos_token_id: int = 248044
    eos_token_id: Union[int, List[int]] = 248044
    backbone_seed: int = BACKBONE_SEED
    embed_seed: int = EMBED_SEED
    lm_head_seed: int = LM_HEAD_SEED

    @property
    def rotary_dim(self) -> int:
        return int(self.head_dim * self.partial_rotary_factor)

    @property
    def hc_hidden_size(self) -> int:
        return self.hc_count * self.hidden_size

    @property
    def eos_id_int(self) -> int:
        return int(self.eos_token_id[0] if isinstance(self.eos_token_id, list) else self.eos_token_id)

    def is_linear_layer(self, layer_idx: int) -> bool:
        if self.layer_types is not None and layer_idx < len(self.layer_types):
            return self.layer_types[layer_idx] == "linear_attention"
        return (layer_idx + 1) % self.full_attention_interval != 0

    def has_ple(self, layer_idx: int) -> bool:
        return (layer_idx + 1) in self.ple_layer_ids

    @classmethod
    def from_dict(cls, params: Dict[str, Any]) -> "CoastlineQwen4Config":
        src = params["text_config"] if isinstance(params.get("text_config"), dict) else params
        rope_params = src.get("rope_parameters") or {}
        rope_theta = rope_params.get("rope_theta", src.get("rope_theta", cls.rope_theta))
        partial_rotary_factor = rope_params.get(
            "partial_rotary_factor",
            src.get("partial_rotary_factor", cls.partial_rotary_factor),
        )
        valid_fields = set(inspect.signature(cls).parameters.keys())
        kwargs: Dict[str, Any] = {}
        for k, v in src.items():
            if k in valid_fields:
                kwargs[k] = v
        kwargs["rope_theta"] = float(rope_theta)
        kwargs["partial_rotary_factor"] = float(partial_rotary_factor)
        if "ple_layer_ids" in kwargs and isinstance(kwargs["ple_layer_ids"], list):
            kwargs["ple_layer_ids"] = tuple(int(x) for x in kwargs["ple_layer_ids"])
        return cls(**kwargs)

    @classmethod
    def from_json(cls, path: str | Path) -> "CoastlineQwen4Config":
        return cls.from_dict(json.loads(Path(path).read_text()))


# ==============================================================================
# 2. Core Building Blocks (Norms, Coastline Linear, Embedding, LM Head)
# ==============================================================================


class Qwen4ZeroCenteredRMSNorm(nn.Module):
    """Zero-centered RMSNorm (`1.0 + weight` in FP32) with optional `group_size`."""

    def __init__(self, dims: int, group_size: Optional[int] = None, eps: float = 1e-6) -> None:
        super().__init__()
        self.dims = int(dims)
        self.group_size = int(group_size) if group_size is not None else None
        self.eps = float(eps)
        self.weight_plus_1 = mx.ones((self.dims,), dtype=mx.float32)

    def load_raw_weight(self, raw_weight: mx.array) -> None:
        self.weight_plus_1 = 1.0 + raw_weight.astype(mx.float32)

    def __call__(self, x: mx.array) -> mx.array:
        x_f = x.astype(mx.float32)
        if self.group_size is not None:
            orig_shape = x.shape
            n_g = self.dims // self.group_size
            xg = x_f.reshape(*orig_shape[:-1], n_g, self.group_size)
            out = mx.fast.rms_norm(xg, None, self.eps).reshape(orig_shape)
            return (out * self.weight_plus_1).astype(x.dtype)
        return mx.fast.rms_norm(x_f, self.weight_plus_1, self.eps).astype(x.dtype)


class Qwen4RMSNormGated(nn.Module):
    """Raw Gated RMSNorm (NO +1.0) with configurable activation (`sigmoid` for Qwen4 GDN!)."""

    def __init__(self, hidden_size: int, eps: float = 1e-6, activation: str = "sigmoid") -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.eps = float(eps)
        self.activation = str(activation)
        self.weight = mx.ones((self.hidden_size,), dtype=mx.bfloat16)

    def load_raw_weight(self, raw_weight: mx.array) -> None:
        self.weight = raw_weight.astype(mx.bfloat16)

    def __call__(self, x: mx.array, gate: mx.array) -> mx.array:
        in_dtype = x.dtype
        normed = mx.fast.rms_norm(x.astype(mx.float32), None, self.eps).astype(in_dtype)
        normed = normed * self.weight.astype(in_dtype)
        g_f = gate.astype(mx.float32)
        act = mx.sigmoid(g_f) if self.activation == "sigmoid" else nn.silu(g_f)
        return (normed.astype(mx.float32) * act).astype(in_dtype)


class Qwen4QuantLinear(nn.Module):
    """Coastline 2.00 / 3.00 bpw rotated linear projection with power-of-2 Metal Basis."""

    def __init__(
        self,
        m: int,
        n: int,
        bpw: float,
        packed: mx.array,
        row_alpha: mx.array,
        lut: mx.array,
        basis_left: Optional[PowerOf2BasisMLX],
        basis_right: Optional[PowerOf2BasisMLX],
        bias: Optional[mx.array] = None,
        use_soa: bool = False,
        lut_mode: str = "l1_8k",
        split_k: int = 1,
        num_sg: int = 2,
        mt_per_sg: int = 1,
    ) -> None:
        super().__init__()
        self.m = int(m)
        self.n = int(n)
        self.bpw = float(bpw)
        self.soa: Optional[mx.array] = repack_lane_soa_mlx(packed, m, n, bpw) if use_soa else None
        self.packed: Optional[mx.array] = None if use_soa else packed
        self.row_alpha = row_alpha.astype(mx.float16)
        self.lut = lut.astype(mx.float16)
        self.paired_lut: Optional[mx.array] = None
        self.basis_left = basis_left
        self.basis_right = basis_right
        self.bias = bias
        self.lut_mode = str(lut_mode)
        self.split_k = int(split_k)
        self.num_sg = int(num_sg)
        self.mt_per_sg = int(mt_per_sg)
        if use_soa and lut_mode == "paired":
            self.paired_lut = build_paired_lut_200(self.lut) if round(self.bpw, 2) == 2.0 else build_paired_lut_300(self.lut)

    def __call__(
        self,
        x: mx.array,
        apply_right: bool = True,
        apply_left: bool = True,
        out_dtype: Optional[mx.Dtype] = None,
    ) -> mx.array:
        eff_dtype = x.dtype if out_dtype is None else out_dtype
        if apply_right and self.basis_right is not None:
            b = x.size // self.n
            if b <= 8:
                rot_dtype = mx.float32
            elif qwen4_fp16_prefill_enabled() or qwen4_fused_prefill_mma_enabled():
                rot_dtype = mx.float16
            else:
                rot_dtype = mx.bfloat16
            x_in = self.basis_right.apply_last(x, out_dtype=rot_dtype)
        else:
            x_in = x
        y_rot = cquant_linear_rot(
            x_in,
            packed=self.packed,
            soa=self.soa,
            lut=self.lut,
            row_alpha=self.row_alpha,
            m=self.m,
            n=self.n,
            bpw=self.bpw,
            lut_mode=self.lut_mode,
            paired_lut=self.paired_lut,
            split_k=self.split_k,
            num_sg=self.num_sg,
            mt_per_sg=self.mt_per_sg,
        )
        if self.bias is not None:
            if apply_left and self.basis_left is not None:
                y = self.basis_left.apply_last_inv(y_rot, out_dtype=mx.float32)
            else:
                y = y_rot.astype(mx.float32)
            return (y + self.bias.astype(mx.float32)).astype(eff_dtype)
        if apply_left and self.basis_left is not None:
            return self.basis_left.apply_last_inv(y_rot, out_dtype=eff_dtype)
        return y_rot.astype(eff_dtype)


class Qwen4QuantEmbedding(nn.Module):
    """Sparse 2.00 bpw row256 token embedding (`248,320 x 2,048`, 512 B/token)."""

    def __init__(
        self,
        packed: mx.array,
        row_alpha: mx.array,
        lut: mx.array,
        hidden_size: int = 2048,
        seed: int = EMBED_SEED,
    ) -> None:
        super().__init__()
        self.packed = packed
        self.row_alpha = row_alpha.astype(mx.float16)
        self.lut = lut.astype(mx.float16)
        self.hidden_size = int(hidden_size)
        self.basis = get_qwen4_basis(self.hidden_size, seed)

    def __call__(self, input_ids: mx.array) -> mx.array:
        y_rot = embed_lookup_cquant_200_mlx(self.packed, self.lut, self.row_alpha, input_ids, self.hidden_size)
        return self.basis.apply_last_inv(y_rot, out_dtype=mx.bfloat16)


_LM_HEAD_SHORTLIST_B_PARAM_CACHE: Dict[int, mx.array] = {}


def _get_lm_head_shortlist_b_param(b: int) -> mx.array:
    arr = _LM_HEAD_SHORTLIST_B_PARAM_CACHE.get(b)
    if arr is None:
        arr = mx.array([b], dtype=mx.uint32)
        _LM_HEAD_SHORTLIST_B_PARAM_CACHE[b] = arr
    return arr


@functools.lru_cache(maxsize=None)
def _get_lm_head_shortlist_gemv_300_soa_kernel(num_sg: int = 4):
    """Zero-RAM shortlist-indexed 3.00 bpw TG8K SoA GEMV (`B == 1`)."""
    n_threads = num_sg * 32

    def _tile_fma(u_expr: str, col_expr: str) -> str:
        return f"""{{
            uint _u = ({u_expr});
            uint _up = metal::simd_shuffle(_u, ushort(prev_lane));
            float4 _xv0 = *reinterpret_cast<const device float4*>(x_row + ({col_expr}));
            float4 _xv1 = *reinterpret_cast<const device float4*>(x_row + ({col_expr}) + 4u);
            acc0 = metal::fma(float2(float(tg_lut[((_up & 0x1FFu) << 3) | (_u >> 21)]),
                                     float(tg_lut[((_up & 0x3Fu) << 6) | ((_u >> 18) & 0x3Fu)])), _xv0.xy, acc0);
            acc1 = metal::fma(float2(float(tg_lut[((_up & 0x7u) << 9) | ((_u >> 15) & 0x1FFu)]),
                                     float(tg_lut[(_u >> 12) & 0xFFFu])), _xv0.zw, acc1);
            acc0 = metal::fma(float2(float(tg_lut[(_u >>  9) & 0xFFFu]),
                                     float(tg_lut[(_u >>  6) & 0xFFFu])), _xv1.xy, acc0);
            acc1 = metal::fma(float2(float(tg_lut[(_u >>  3) & 0xFFFu]),
                                     float(tg_lut[ _u        & 0xFFFu])), _xv1.zw, acc1);
        }}"""

    source = f"""
        uint tid = thread_position_in_threadgroup.x;
        uint sg = tid >> 5;
        uint lane = tid & 31u;
        uint prev_lane = (lane + 31u) & 31u;
        uint n_active = uint(tile_ids_shape[0]);
        uint kb_total = uint(soa_shape[1]);

        threadgroup uint4 tg_u4[512];
        threadgroup half* tg_lut = reinterpret_cast<threadgroup half*>(tg_u4);
        const device uint4* s4 = reinterpret_cast<const device uint4*>(lut);
        for (uint idx = tid; idx < 512u; idx += {n_threads}u) {{
            tg_u4[idx] = s4[idx];
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint out_tile = threadgroup_position_in_grid.x * {num_sg}u + sg;
        if (out_tile >= n_active) return;
        uint m_tile = tile_ids[out_tile];

        uint local_r = lane >> 1;
        uint local_c0 = (lane & 1u) << 3;
        const device float* x_row = x;
        float2 acc0 = float2(0.0f);
        float2 acc1 = float2(0.0f);

        for (uint kb = 0u; kb < kb_total; ++kb) {{
            ulong blk_idx = ulong(m_tile) * ulong(kb_total) + ulong(kb);
            const device uint4* p4 = reinterpret_cast<const device uint4*>(soa) + (blk_idx * 3ul) * 32ul + ulong(lane);
            uint4 c0 = p4[0];
            uint4 c1 = p4[32];
            uint4 c2 = p4[64];
            uint k0 = kb * 256u + local_c0;
            {_tile_fma("c0.x >> 8",                              "k0 +   0u")}
            {_tile_fma("((c0.x & 0xFFu) << 16) | (c0.y >> 16)",  "k0 +  16u")}
            {_tile_fma("((c0.y & 0xFFFFu) << 8) | (c0.z >> 24)", "k0 +  32u")}
            {_tile_fma("c0.z & 0xFFFFFFu",                       "k0 +  48u")}
            {_tile_fma("c0.w >> 8",                              "k0 +  64u")}
            {_tile_fma("((c0.w & 0xFFu) << 16) | (c1.x >> 16)",  "k0 +  80u")}
            {_tile_fma("((c1.x & 0xFFFFu) << 8) | (c1.y >> 24)", "k0 +  96u")}
            {_tile_fma("c1.y & 0xFFFFFFu",                       "k0 + 112u")}
            {_tile_fma("c1.z >> 8",                              "k0 + 128u")}
            {_tile_fma("((c1.z & 0xFFu) << 16) | (c1.w >> 16)",  "k0 + 144u")}
            {_tile_fma("((c1.w & 0xFFFFu) << 8) | (c2.x >> 24)", "k0 + 160u")}
            {_tile_fma("c2.x & 0xFFFFFFu",                       "k0 + 176u")}
            {_tile_fma("c2.y >> 8",                              "k0 + 192u")}
            {_tile_fma("((c2.y & 0xFFu) << 16) | (c2.z >> 16)",  "k0 + 208u")}
            {_tile_fma("((c2.z & 0xFFFFu) << 8) | (c2.w >> 24)", "k0 + 224u")}
            {_tile_fma("c2.w & 0xFFFFFFu",                       "k0 + 240u")}
        }}

        float2 _as = acc0 + acc1;
        float acc = _as.x + _as.y;
        acc += metal::simd_shuffle_xor(acc, ushort(1));
        if ((lane & 1u) == 0u) {{
            uint src_row = m_tile * 16u + local_r;
            uint dst_row = out_tile * 16u + local_r;
            out[dst_row] = acc * float(row_alpha[src_row]);
        }}
    """
    return mx.fast.metal_kernel(
        name=f"qwen4_lm_head_shortlist_gemv_300_sg{num_sg}",
        input_names=["x", "soa", "lut", "row_alpha", "tile_ids"],
        output_names=["out"],
        source=source,
        ensure_row_contiguous=True,
    )


@functools.lru_cache(maxsize=None)
def _get_lm_head_shortlist_smallb_300_soa_kernel(num_sg: int = 4):
    """Zero-RAM shortlist-indexed 3.00 bpw TG8K + `simdgroup_half8x8` MMA (`2 <= B <= 8`)."""
    n_threads = num_sg * 32

    def _tile_sgmm(u_expr: str, k_off: int) -> str:
        return f"""{{
            uint _u = ({u_expr});
            uint _up = metal::simd_shuffle(_u, ushort(prev_lane));
            threadgroup half* _wp = w_sg + local_r * 16u + local_c0;
            _wp[0] = tg_lut[((_up & 0x1FFu) << 3) | (_u >> 21)];
            _wp[1] = tg_lut[((_up & 0x3Fu) << 6) | ((_u >> 18) & 0x3Fu)];
            _wp[2] = tg_lut[((_up & 0x7u) << 9) | ((_u >> 15) & 0x1FFu)];
            _wp[3] = tg_lut[(_u >> 12) & 0xFFFu];
            _wp[4] = tg_lut[(_u >>  9) & 0xFFFu];
            _wp[5] = tg_lut[(_u >>  6) & 0xFFFu];
            _wp[6] = tg_lut[(_u >>  3) & 0xFFFu];
            _wp[7] = tg_lut[ _u        & 0xFFFu];
            metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
            metal::simdgroup_half8x8 wb00, wb01, wb10, wb11, xa0, xa1;
            metal::simdgroup_load(wb00, w_sg + 0u,   16ul, ulong2(0, 0), true);
            metal::simdgroup_load(wb01, w_sg + 8u,   16ul, ulong2(0, 0), true);
            metal::simdgroup_load(wb10, w_sg + 128u, 16ul, ulong2(0, 0), true);
            metal::simdgroup_load(wb11, w_sg + 136u, 16ul, ulong2(0, 0), true);
            const device half* _xbase = x + ulong(kb * 256u + {k_off}u);
            metal::simdgroup_load(xa0, _xbase, ulong(n_cols));
            metal::simdgroup_load(xa1, _xbase + 8ul, ulong(n_cols));
            metal::simdgroup_multiply_accumulate(acc0, xa0, wb00, acc0);
            metal::simdgroup_multiply_accumulate(acc1, xa0, wb10, acc1);
            metal::simdgroup_multiply_accumulate(acc0, xa1, wb01, acc0);
            metal::simdgroup_multiply_accumulate(acc1, xa1, wb11, acc1);
            metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
        }}"""

    source = f"""
        uint tid = thread_position_in_threadgroup.x;
        uint sg = tid >> 5;
        uint lane = tid & 31u;
        uint prev_lane = (lane + 31u) & 31u;
        uint chunk = threadgroup_position_in_grid.x;
        uint n_active = uint(tile_ids_shape[0]);
        uint kb_total = uint(soa_shape[1]);
        uint batch_b = b_param[0];

        threadgroup uint4 tg_u4[512]; // 8 KB LUT
        threadgroup half* tg_lut = reinterpret_cast<threadgroup half*>(tg_u4);
        threadgroup half w_tg[{num_sg}][256];
        const device uint4* s4 = reinterpret_cast<const device uint4*>(lut);
        for (uint idx = tid; idx < 512u; idx += {n_threads}u) {{
            tg_u4[idx] = s4[idx];
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint out_tile = chunk * {num_sg}u + sg;
        if (out_tile >= n_active) return;
        uint m_tile = tile_ids[out_tile];

        uint n_cols = kb_total * 256u;
        uint out_rows = n_active * 16u;
        uint local_r = lane >> 1;
        uint local_c0 = (lane & 1u) << 3;
        threadgroup half* w_sg = w_tg[sg];
        threadgroup float* c_sg = reinterpret_cast<threadgroup float*>(w_sg);

        metal::simdgroup_float8x8 acc0 = metal::make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        metal::simdgroup_float8x8 acc1 = metal::make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        for (uint kb = 0u; kb < kb_total; ++kb) {{
            ulong blk_idx = ulong(m_tile) * ulong(kb_total) + ulong(kb);
            const device uint4* p4 = reinterpret_cast<const device uint4*>(soa) + (blk_idx * 3ul) * 32ul + ulong(lane);
            uint4 c0 = p4[0];
            uint4 c1 = p4[32];
            uint4 c2 = p4[64];
            {_tile_sgmm("c0.x >> 8", 0)}
            {_tile_sgmm("((c0.x & 0xFFu) << 16) | (c0.y >> 16)", 16)}
            {_tile_sgmm("((c0.y & 0xFFFFu) << 8) | (c0.z >> 24)", 32)}
            {_tile_sgmm("c0.z & 0xFFFFFFu", 48)}
            {_tile_sgmm("c0.w >> 8", 64)}
            {_tile_sgmm("((c0.w & 0xFFu) << 16) | (c1.x >> 16)", 80)}
            {_tile_sgmm("((c1.x & 0xFFFFu) << 8) | (c1.y >> 24)", 96)}
            {_tile_sgmm("c1.y & 0xFFFFFFu", 112)}
            {_tile_sgmm("c1.z >> 8", 128)}
            {_tile_sgmm("((c1.z & 0xFFu) << 16) | (c1.w >> 16)", 144)}
            {_tile_sgmm("((c1.w & 0xFFFFu) << 8) | (c2.x >> 24)", 160)}
            {_tile_sgmm("c2.x & 0xFFFFFFu", 176)}
            {_tile_sgmm("c2.y >> 8", 192)}
            {_tile_sgmm("((c2.y & 0xFFu) << 16) | (c2.z >> 16)", 208)}
            {_tile_sgmm("((c2.z & 0xFFFFu) << 8) | (c2.w >> 24)", 224)}
            {_tile_sgmm("c2.w & 0xFFFFFFu", 240)}
        }}

        metal::simdgroup_store(acc0, c_sg, 8ul);
        metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
        for (uint _i = lane; _i < 64u; _i += 32u) {{
            uint _br = _i >> 3;
            if (_br < batch_b) {{
                uint _src_row = m_tile * 16u + (_i & 7u);
                uint _dst_row = out_tile * 16u + (_i & 7u);
                out[ulong(_br) * ulong(out_rows) + ulong(_dst_row)] = c_sg[_i] * float(row_alpha[_src_row]);
            }}
        }}
        metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
        metal::simdgroup_store(acc1, c_sg, 8ul);
        metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
        for (uint _i = lane; _i < 64u; _i += 32u) {{
            uint _br = _i >> 3;
            if (_br < batch_b) {{
                uint _src_row = m_tile * 16u + 8u + (_i & 7u);
                uint _dst_row = out_tile * 16u + 8u + (_i & 7u);
                out[ulong(_br) * ulong(out_rows) + ulong(_dst_row)] = c_sg[_i] * float(row_alpha[_src_row]);
            }}
        }}
    """
    return mx.fast.metal_kernel(
        name=f"qwen4_lm_head_shortlist_smallb_300_sg{num_sg}",
        input_names=["x", "soa", "lut", "row_alpha", "tile_ids", "b_param"],
        output_names=["out"],
        source=source,
        header="#include <metal_simdgroup_matrix>\n",
        ensure_row_contiguous=True,
    )


@functools.lru_cache(maxsize=1)
def _get_lm_head_shortlist_raw_300_kernel():
    """Zero-RAM shortlist-indexed raw 3.00 bpw `[mt*kt, 96]` GEMV (`B >= 1`)."""
    source = r"""
        uint lane = thread_position_in_threadgroup.x; // 0..31
        uint out_tile = threadgroup_position_in_grid.x;
        uint b_idx = threadgroup_position_in_grid.y;
        uint n_active = uint(tile_ids_shape[0]);
        if (out_tile >= n_active) return;

        uint m_tile = tile_ids[out_tile];
        uint n_cols = uint(x_shape[1]);
        uint kt = n_cols >> 4;
        uint local_r = lane >> 1;
        uint local_c0 = (lane & 1u) << 3;

        const device float* x_row = x + ulong(b_idx) * ulong(n_cols);
        float acc = 0.0f;
        uint seq_base = m_tile * kt;
        for (uint k_t = 0u; k_t < kt; ++k_t) {
            uint seq_idx = seq_base + k_t;
            ulong pbase = ulong(seq_idx) * 96ul + ulong(lane) * 3ul;
            uint u24 = (uint(packed[pbase]) << 16) | (uint(packed[pbase + 1ul]) << 8) | uint(packed[pbase + 2ul]);
            uint u24_prev = metal::simd_shuffle(u24, ushort((lane + 31u) & 31u));
            ulong w33 = (ulong(u24_prev & 0x1FFu) << 24) | ulong(u24);
            float w0 = float(lut[(w33 >> 21) & 0xFFFul]);
            float w1 = float(lut[(w33 >> 18) & 0xFFFul]);
            float w2 = float(lut[(w33 >> 15) & 0xFFFul]);
            float w3 = float(lut[(w33 >> 12) & 0xFFFul]);
            float w4 = float(lut[(w33 >>  9) & 0xFFFul]);
            float w5 = float(lut[(w33 >>  6) & 0xFFFul]);
            float w6 = float(lut[(w33 >>  3) & 0xFFFul]);
            float w7 = float(lut[ w33        & 0xFFFul]);

            uint col0 = k_t * 16u + local_c0;
            float4 xv0 = *reinterpret_cast<const device float4*>(x_row + col0);
            float4 xv1 = *reinterpret_cast<const device float4*>(x_row + col0 + 4u);
            acc = metal::fma(w0, xv0.x, acc);
            acc = metal::fma(w1, xv0.y, acc);
            acc = metal::fma(w2, xv0.z, acc);
            acc = metal::fma(w3, xv0.w, acc);
            acc = metal::fma(w4, xv1.x, acc);
            acc = metal::fma(w5, xv1.y, acc);
            acc = metal::fma(w6, xv1.z, acc);
            acc = metal::fma(w7, xv1.w, acc);
        }
        acc += metal::simd_shuffle_xor(acc, ushort(1));
        if ((lane & 1u) == 0u) {
            uint src_row = m_tile * 16u + local_r;
            uint dst_row = out_tile * 16u + local_r;
            uint out_rows = n_active * 16u;
            out[ulong(b_idx) * ulong(out_rows) + ulong(dst_row)] = acc * float(row_alpha[src_row]);
        }
    """
    return mx.fast.metal_kernel(
        name="qwen4_lm_head_shortlist_raw_300",
        input_names=["x", "packed", "lut", "row_alpha", "tile_ids"],
        output_names=["out"],
        source=source,
        ensure_row_contiguous=True,
    )


class Qwen4QuantLMHead(nn.Module):
    """3.00 bpw input-rotated LM head (`248,320 x 2,048`), right-only Basis `seed=9502`."""

    def __init__(
        self,
        packed: mx.array,
        row_alpha: mx.array,
        lut: mx.array,
        vocab_size: int = 248320,
        hidden_size: int = 2048,
        seed: int = LM_HEAD_SEED,
        use_soa: bool = False,
        lut_mode: str = "l1_8k",
        num_sg: int = 4,
        mt_per_sg: int = 1,
    ) -> None:
        super().__init__()
        self.vocab_size = int(vocab_size)
        self.hidden_size = int(hidden_size)
        self.basis_right = get_qwen4_basis(self.hidden_size, seed)
        self.proj = Qwen4QuantLinear(
            m=self.vocab_size,
            n=self.hidden_size,
            bpw=3.0,
            packed=packed,
            row_alpha=row_alpha,
            lut=lut,
            basis_left=None,
            basis_right=self.basis_right,
            use_soa=use_soa,
            lut_mode=lut_mode,
            split_k=1,
            num_sg=num_sg,
            mt_per_sg=mt_per_sg,
        )

    def __call__(self, x: mx.array) -> mx.array:
        # For large prefill (B*T > 8), chunk vocab to keep temp FP16/BF16 matrix < 128 MB
        b_tot = x.size // self.hidden_size
        if b_tot <= 8:
            return self.proj(x, apply_right=True, apply_left=False)
        orig_shape = x.shape
        use_fused_mma = (
            qwen4_fused_prefill_mma_enabled()
            and self.proj.soa is not None
            and (self.hidden_size % 256 == 0)
        )
        use_fp16 = qwen4_fp16_prefill_enabled()
        mm_dtype = mx.float16 if (use_fp16 or use_fused_mma) else mx.bfloat16
        x_rot = self.basis_right.apply_last(x.reshape(b_tot, self.hidden_size), out_dtype=mm_dtype)
        chunk_v = 31040  # 248320 / 8, multiple of 16
        outs = []
        for i in range(0, self.vocab_size, chunk_v):
            v1 = min(i + chunk_v, self.vocab_size)
            cv = v1 - i
            if use_fused_mma:
                assert self.proj.soa is not None
                mt0 = i // 16
                mt1 = v1 // 16
                y_blk = cquant_prefill_mma_soa(
                    x_rot,
                    self.proj.soa[mt0:mt1],
                    self.proj.lut,
                    self.proj.row_alpha[i:v1],
                    cv,
                    self.hidden_size,
                    3.0,
                )
            else:
                if self.proj.soa is not None:
                    mt0 = i // 16
                    mt1 = v1 // 16
                    q_blk = unpack_soa_to_dense_mlx(
                        self.proj.soa[mt0:mt1], self.proj.lut, cv, self.hidden_size, 3.0, out_dtype=mm_dtype
                    )
                else:
                    t0 = (i // 16) * (self.hidden_size // 16)
                    t1 = t0 + (cv // 16) * (self.hidden_size // 16)
                    assert self.proj.packed is not None
                    q_blk = unpack_cquant_to_dense_mlx(
                        self.proj.packed[t0:t1], self.proj.lut, cv, self.hidden_size, 3.0, out_dtype=mm_dtype
                    )
                y_blk = mx.matmul(x_rot, q_blk.T).astype(mx.float32) * self.proj.row_alpha[i:v1].astype(mx.float32)
            outs.append(y_blk.astype(mx.bfloat16))
        return mx.concatenate(outs, axis=-1).reshape(*orig_shape[:-1], self.vocab_size)

    def forward_shortlist(self, x: mx.array, tile_ids: mx.array) -> mx.array:
        """Zero-RAM shortlist LM head evaluating ONLY the 16-row tiles in `tile_ids`."""
        orig_shape = x.shape
        eff_dtype = x.dtype
        tids = tile_ids.reshape(-1).astype(mx.uint32)
        n_active = int(tids.shape[0])
        if n_active == 0:
            return mx.zeros((*orig_shape[:-1], 0), dtype=eff_dtype)

        b_tot = x.size // self.hidden_size
        out_rows = n_active * 16
        lut_h = self.proj.lut if self.proj.lut.dtype == mx.float16 else self.proj.lut.astype(mx.float16)
        ra_h = (
            self.proj.row_alpha
            if self.proj.row_alpha.dtype == mx.float16
            else self.proj.row_alpha.astype(mx.float16)
        )

        if b_tot <= 8:
            x_rot = self.basis_right.apply_last(x.reshape(b_tot, self.hidden_size), out_dtype=mx.float32)
            if self.proj.soa is not None:
                eff_sg = 4
                n_tg_x = (n_active + eff_sg - 1) // eff_sg
                if b_tot == 1:
                    k = _get_lm_head_shortlist_gemv_300_soa_kernel(eff_sg)
                    y_f32 = k(
                        inputs=[x_rot.reshape(self.hidden_size), self.proj.soa, lut_h, ra_h, tids],
                        grid=(n_tg_x * eff_sg * 32, 1, 1),
                        threadgroup=(eff_sg * 32, 1, 1),
                        output_shapes=[(1, out_rows)],
                        output_dtypes=[mx.float32],
                    )[0]
                else:
                    x_h = x_rot.astype(mx.float16)
                    if b_tot < 8:
                        x_h = mx.pad(x_h, [(0, 8 - b_tot), (0, 0)])
                    k = _get_lm_head_shortlist_smallb_300_soa_kernel(eff_sg)
                    y_f32 = k(
                        inputs=[
                            x_h,
                            self.proj.soa,
                            lut_h,
                            ra_h,
                            tids,
                            _get_lm_head_shortlist_b_param(b_tot),
                        ],
                        grid=(n_tg_x * eff_sg * 32, 1, 1),
                        threadgroup=(eff_sg * 32, 1, 1),
                        output_shapes=[(b_tot, out_rows)],
                        output_dtypes=[mx.float32],
                    )[0]
                return y_f32.astype(eff_dtype).reshape(*orig_shape[:-1], out_rows)

            assert self.proj.packed is not None
            k_raw = _get_lm_head_shortlist_raw_300_kernel()
            y_f32 = k_raw(
                inputs=[x_rot, self.proj.packed, lut_h, ra_h, tids],
                grid=(n_active * 32, b_tot, 1),
                threadgroup=(32, 1, 1),
                output_shapes=[(b_tot, out_rows)],
                output_dtypes=[mx.float32],
            )[0]
            return y_f32.astype(eff_dtype).reshape(*orig_shape[:-1], out_rows)

        # Large-batch fallback (`b_tot > 8`): chunk tiles to keep transient dense buffer small.
        mm_dtype = mx.float16 if qwen4_fp16_prefill_enabled() else mx.bfloat16
        x_rot = self.basis_right.apply_last(x.reshape(b_tot, self.hidden_size), out_dtype=mm_dtype)
        chunk_tiles = 1940  # 31,040 rows
        kt = self.hidden_size // 16
        outs = []
        for t0 in range(0, n_active, chunk_tiles):
            t1 = min(t0 + chunk_tiles, n_active)
            sub_tids = tids[t0:t1]
            c_tiles = t1 - t0
            cv = c_tiles * 16
            if self.proj.soa is not None:
                q_blk = unpack_soa_to_dense_mlx(
                    self.proj.soa[sub_tids], lut_h, cv, self.hidden_size, 3.0, out_dtype=mm_dtype
                )
            else:
                assert self.proj.packed is not None
                pk_3d = self.proj.packed.reshape(self.vocab_size // 16, kt, 96)
                pk_sub = mx.contiguous(pk_3d[sub_tids].reshape(c_tiles * kt, 96))
                q_blk = unpack_cquant_to_dense_mlx(
                    pk_sub, lut_h, cv, self.hidden_size, 3.0, out_dtype=mm_dtype
                )
            row_ids = (sub_tids[:, None] * mx.array(16, dtype=mx.uint32) + mx.arange(16, dtype=mx.uint32)[None, :]).reshape(-1)
            y_blk = mx.matmul(x_rot, q_blk.T).astype(mx.float32) * ra_h[row_ids].astype(mx.float32)
            outs.append(y_blk.astype(eff_dtype))
        return mx.concatenate(outs, axis=-1).reshape(*orig_shape[:-1], out_rows)

    def forward_argmax_top2(self, x: mx.array) -> Tuple[mx.array, mx.array, mx.array]:
        """Return `(top1_idx uint32, top1_val float32, top2_val float32)` via fused zero-logits LM head when eligible."""
        orig_shape = x.shape
        b_tot = x.size // self.hidden_size
        valid_v = qwen4_valid_vocab(int(self.vocab_size))
        if (
            1 <= b_tot <= 16
            and self.proj.soa is not None
            and round(self.proj.bpw, 2) == 3.0
            and self.vocab_size % 16 == 0
            and self.hidden_size % 256 == 0
            and qwen4_fused_lm_head_argmax_enabled()
            and not (b_tot > 1 and verify_fp32_parity_enabled())
        ):
            x_rot = self.basis_right.apply_last(
                x.reshape(b_tot, self.hidden_size), out_dtype=mx.float32
            )
            i1, v1, v2 = cquant_lm_head_argmax_top2_soa(
                x_rot,
                self.proj.soa,
                self.proj.lut,
                self.proj.row_alpha,
                self.vocab_size,
                self.hidden_size,
                valid_vocab=valid_v,
                bpw=self.proj.bpw,
            )
            out_shape = orig_shape[:-1]
            return i1.reshape(out_shape), v1.reshape(out_shape), v2.reshape(out_shape)
        return parallel_argmax_top2(self(x), axis=-1, valid_vocab=valid_v)

    def forward_argmax(self, x: mx.array) -> mx.array:
        """Evaluate argmax token IDs (`uint32`), using fused zero-logits LM head when eligible."""
        return self.forward_argmax_top2(x)[0]


# ==============================================================================
# 3. HyperConnection (4-Stream Rank-256 Gated Residual)
# ==============================================================================


class Qwen4GatedResidual(nn.Module):
    """4-stream rank-256 HyperConnection matching `Qwen4ExpTextGatedResidual`."""

    def __init__(self, config: CoastlineQwen4Config, use_combine: bool = True) -> None:
        super().__init__()
        self.hc_count = int(config.hc_count)
        self.hidden_size = int(config.hidden_size)
        self.hc_hidden_size = self.hc_count * self.hidden_size
        self.hc_norm = Qwen4ZeroCenteredRMSNorm(self.hc_hidden_size, group_size=self.hidden_size, eps=config.rms_norm_eps)
        self.input_mix_weight_down: Optional[Qwen4QuantLinear] = None
        self.input_mix_weight_up: Optional[Qwen4QuantLinear] = None
        self.block_inject_weight: Optional[mx.array] = None  # (4, 8192) BF16
        self.use_combine = bool(use_combine)
        self.use_fused_hc = False
        self.use_hc_v2 = False
        self.use_hc_fuse = False
        self.use_megakernel_hc = False
        self._eps_mx = mx.array([config.rms_norm_eps], dtype=mx.float32)
        mx.eval(self._eps_mx)
        self.basis_8192_r = get_qwen4_basis(self.hc_hidden_size, BACKBONE_RIGHT_SEED)
        self.basis_8192_l = get_qwen4_basis(self.hc_hidden_size, BACKBONE_LEFT_SEED)
        self.basis_256_l = get_qwen4_basis(int(config.hc_lowrank), BACKBONE_LEFT_SEED)
        self.basis_256_r = get_qwen4_basis(int(config.hc_lowrank), BACKBONE_RIGHT_SEED)

    def supports_hc_v2(self) -> bool:
        return bool(
            self.use_fused_hc
            and self.use_hc_v2
            and self.input_mix_weight_down is not None
            and self.input_mix_weight_up is not None
            and self.input_mix_weight_down.soa is not None
            and self.input_mix_weight_up.soa is not None
            and self.input_mix_weight_down.m == 256
            and self.input_mix_weight_down.n == 8192
            and round(self.input_mix_weight_down.bpw, 2) == 3.0
            and self.input_mix_weight_up.m == 8192
            and self.input_mix_weight_up.n == 256
            and round(self.input_mix_weight_up.bpw, 2) == 3.0
        )

    def supports_hc_multi_fused(self, hyper_input: mx.array) -> bool:
        """Return True if this HC supports multi-row (`2 <= n_tok <= 4096`) fused Metal kernels."""
        return bool(
            self.use_fused_hc
            and hyper_input.dtype == mx.bfloat16
            and self.hc_count == 4
            and self.hidden_size == 2048
            and self.input_mix_weight_down is not None
            and self.input_mix_weight_up is not None
            and self.input_mix_weight_down.soa is not None
            and self.input_mix_weight_up.soa is not None
            and self.input_mix_weight_down.m == 256
            and self.input_mix_weight_down.n == 8192
            and self.input_mix_weight_up.m == 8192
            and self.input_mix_weight_up.n == 256
        )

    def forward_from_normed_multi(
        self,
        hyper_input: mx.array,
        normed: mx.array,
        normed_rot: mx.array,
        inj_w: Optional[mx.array],
        *,
        batch_shape: Tuple[int, int],
    ):
        """Finish multi-row fused HC (`2..4096` tokens) from precomputed `(normed, normed_rot, inj_w)`."""
        assert self.input_mix_weight_down is not None and self.input_mix_weight_up is not None
        n_tok = int(batch_shape[0]) * int(batch_shape[1])
        if (
            2 <= n_tok <= 8
            and self.input_mix_weight_down.soa is not None
            and self.input_mix_weight_down.m == 256
            and self.input_mix_weight_down.n == 8192
            and not verify_fp32_parity_enabled()
        ):
            down_parts = cquant_gemm_small_b_soa(
                normed_rot,
                self.input_mix_weight_down.soa,
                self.input_mix_weight_down.lut,
                self.input_mix_weight_down.row_alpha,
                self.input_mix_weight_down.m,
                self.input_mix_weight_down.n,
                self.input_mix_weight_down.bpw,
                num_sg=self.input_mix_weight_down.num_sg,
                split_k=8,
                return_partials=True,
            )
            mid_rot = fused_hc_mid_rht256_silu_rht256_splitk_small_b(
                down_parts, self.basis_256_l.signs, self.basis_256_r.signs, out_dtype=mx.float16
            )
        else:
            down_rot = self.input_mix_weight_down(normed_rot, apply_right=False, apply_left=False)
            mid_rot = fused_hc_mid_rht256_silu_rht256_small_b(
                down_rot, self.basis_256_l.signs, self.basis_256_r.signs, out_dtype=mx.float16
            )
        up_rot = self.input_mix_weight_up(mid_rot, apply_right=False, apply_left=False)
        mixed = fused_hc_epilogue_rht8192_mix_small_b(
            up_rot, normed, self.basis_8192_l.signs, out_batch_shape=batch_shape
        )
        if not self.use_combine:
            return mixed
        return mixed, hyper_input, inj_w

    def __call__(self, hyper_input: mx.array):
        B, T, _ = hyper_input.shape
        assert self.input_mix_weight_down is not None and self.input_mix_weight_up is not None

        if self.use_fused_hc and B == 1 and T == 1:
            if self.supports_hc_v2():
                if self.use_hc_fuse:
                    normed, normed_rot, _ = fused_hc_prologue_8192(
                        hyper_input,
                        self.hc_norm.weight_plus_1,
                        self.basis_8192_r.signs,
                        self.hc_norm.eps,
                        None,
                    )
                    return self.forward_from_prologue(hyper_input, normed, normed_rot)
                normed, normed_rot, inj_w = fused_hc_prologue_8192(
                    hyper_input,
                    self.hc_norm.weight_plus_1,
                    self.basis_8192_r.signs,
                    self.hc_norm.eps,
                    self.block_inject_weight if self.use_combine else None,
                )
                down_rot = fused_hc_down_intratg_300(
                    normed_rot,
                    self.input_mix_weight_down.soa,
                    self.input_mix_weight_down.lut,
                    self.input_mix_weight_down.row_alpha,
                )
                up_rot = fused_hc_mid_up_300(
                    down_rot,
                    self.basis_256_l.signs,
                    self.basis_256_r.signs,
                    self.input_mix_weight_up.soa,
                    self.input_mix_weight_up.lut,
                    self.input_mix_weight_up.row_alpha,
                )
                mixed = fused_hc_epilogue_rht8192_mix(up_rot, normed, self.basis_8192_l.signs)
                if not self.use_combine:
                    return mixed
                return mixed, hyper_input, inj_w
            normed, normed_rot, inj_w = fused_hc_prologue_8192(
                hyper_input,
                self.hc_norm.weight_plus_1,
                self.basis_8192_r.signs,
                self.hc_norm.eps,
                self.block_inject_weight if self.use_combine else None,
            )
            down_rot = self.input_mix_weight_down(normed_rot, apply_right=False, apply_left=False)
            mid_rot = fused_hc_mid_rht256_silu_rht256(down_rot, self.basis_256_l.signs, self.basis_256_r.signs)
            up_rot = self.input_mix_weight_up(mid_rot, apply_right=False, apply_left=False)
            mixed = fused_hc_epilogue_rht8192_mix(up_rot, normed, self.basis_8192_l.signs)
            if not self.use_combine:
                return mixed
            return mixed, hyper_input, inj_w

        n_tok = B * T
        use_multi_fused = (
            (2 <= n_tok <= 8 and qwen4_hc_small_b_enabled())
            or (9 <= n_tok <= 4096 and qwen4_hc_prefill_fused_enabled())
        )
        if use_multi_fused and self.supports_hc_multi_fused(hyper_input):
            normed, normed_rot, inj_w = fused_hc_prologue_8192_small_b(
                hyper_input,
                self.hc_norm.weight_plus_1,
                self.basis_8192_r.signs,
                self.hc_norm.eps,
                self.block_inject_weight if self.use_combine else None,
                rot_dtype=mx.float16,
            )
            return self.forward_from_normed_multi(
                hyper_input, normed, normed_rot, inj_w, batch_shape=(B, T)
            )

        normed = self.hc_norm(hyper_input)
        down = nn.silu(self.input_mix_weight_down(normed).astype(mx.float32) / float(self.hc_count)).astype(hyper_input.dtype)
        up = mx.sigmoid(self.input_mix_weight_up(down).astype(mx.float32)).astype(hyper_input.dtype)
        up_4 = up.reshape(B, T, self.hc_count, self.hidden_size)
        normed_4 = normed.reshape(B, T, self.hc_count, self.hidden_size)
        mixed = mx.mean(up_4 * normed_4, axis=-2)
        if not self.use_combine:
            return mixed
        assert self.block_inject_weight is not None
        inj_logits = mx.matmul(normed, self.block_inject_weight.T).astype(mx.float32) / float(self.hc_count)
        inj_w = (2.0 * mx.sigmoid(inj_logits)).astype(hyper_input.dtype)
        return mixed, hyper_input, inj_w

    def forward_from_prologue(
        self,
        hyper_input: mx.array,
        normed: mx.array,
        normed_rot: mx.array,
        signs_right_2048: Optional[mx.array] = None,
    ):
        """Execute HC v2 from precomputed `(normed, normed_rot)`, decoupling `inj_w` and optionally fusing `fwd_Basis_2048`."""
        assert self.input_mix_weight_down is not None and self.input_mix_weight_up is not None
        assert self.input_mix_weight_down.soa is not None and self.input_mix_weight_up.soa is not None
        inj_w = (
            fused_hc_inject_weights_8192(normed, self.block_inject_weight)
            if (self.use_combine and self.block_inject_weight is not None)
            else None
        )
        down_rot = fused_hc_down_intratg_300(
            normed_rot,
            self.input_mix_weight_down.soa,
            self.input_mix_weight_down.lut,
            self.input_mix_weight_down.row_alpha,
        )
        up_rot = fused_hc_mid_up_300(
            down_rot,
            self.basis_256_l.signs,
            self.basis_256_r.signs,
            self.input_mix_weight_up.soa,
            self.input_mix_weight_up.lut,
            self.input_mix_weight_up.row_alpha,
        )
        if signs_right_2048 is not None:
            mixed, mixed_rot = fused_hc_epilogue_rht8192_basis2048(
                up_rot, normed, self.basis_8192_l.signs, signs_right_2048
            )
            if not self.use_combine:
                return mixed, mixed_rot
            return mixed, mixed_rot, hyper_input, inj_w
        mixed = fused_hc_epilogue_rht8192_mix(up_rot, normed, self.basis_8192_l.signs)
        if not self.use_combine:
            return mixed
        return mixed, hyper_input, inj_w


# ==============================================================================
# 4. Layer-2 PLE & Q4_0 Engram (Zero-Copy Metal mmap, MADV CPU mmap, or SSD Stream)
# ==============================================================================

_POSIX_MADV_RANDOM: int = 1
_POSIX_MADV_WILLNEED: int = 3
_MADV_DONTNEED: int = 4
_DARWIN_F_NOCACHE: int = 48
_DARWIN_F_RDAHEAD: int = 45
_ENGRAM_HASH_MULT: int = 2654435761
_DARWIN_MADVISE_LOCK = threading.Lock()
_DARWIN_MADVISE_FN: Optional[Any] = None
_DARWIN_MADVISE_INIT: bool = False


def _get_darwin_madvise() -> Optional[Any]:
    """Return ctypes `libc.madvise(void*, size_t, int) -> int` on macOS/Darwin, else None."""
    global _DARWIN_MADVISE_FN, _DARWIN_MADVISE_INIT
    if sys.platform != "darwin":
        return None
    if _DARWIN_MADVISE_INIT:
        return _DARWIN_MADVISE_FN
    with _DARWIN_MADVISE_LOCK:
        if not _DARWIN_MADVISE_INIT:
            try:
                libc = ctypes.CDLL(None)
                fn = libc.madvise
                fn.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
                fn.restype = ctypes.c_int
                _DARWIN_MADVISE_FN = fn
            except Exception:
                _DARWIN_MADVISE_FN = None
            _DARWIN_MADVISE_INIT = True
    return _DARWIN_MADVISE_FN


def _resolve_engram_bool_env(env_name: str, *, default: bool) -> bool:
    raw = os.environ.get(env_name)
    if raw is None:
        return bool(default)
    norm = raw.strip().lower()
    if norm in ("", "auto"):
        return bool(default)
    if norm in ("1", "true", "yes", "on"):
        return True
    if norm in ("0", "false", "no", "off"):
        return False
    raise ValueError(
        f"Invalid {env_name}={raw!r}; expected auto, 1/0, true/false, yes/no, or on/off."
    )


def _resolve_engram_opt() -> bool:
    """Return True unless explicitly disabled via `COASTLINE_ENGRAM_OPT=0`."""
    return _resolve_engram_bool_env("COASTLINE_ENGRAM_OPT", default=True)


def _resolve_engram_ram_scales() -> bool:
    """Resolve `COASTLINE_ENGRAM_RAM_SCALES` (`auto`: enabled on >= 24 GiB Macs in `ssd_stream`)."""
    return _resolve_engram_bool_env(
        "COASTLINE_ENGRAM_RAM_SCALES", default=(get_host_memory_gib() >= 24.0)
    )


def _resolve_engram_cache_mb() -> float:
    """Resolve `COASTLINE_ENGRAM_CACHE_MB` (`auto`: 64 MiB on >= 24 GiB Macs, 16 MiB on < 24 GiB)."""
    raw = os.environ.get("COASTLINE_ENGRAM_CACHE_MB")
    if raw is None or raw.strip().lower() in ("", "auto"):
        return 64.0 if get_host_memory_gib() >= 24.0 else 16.0
    try:
        val = float(raw.strip())
    except ValueError as exc:
        raise ValueError(
            f"Invalid COASTLINE_ENGRAM_CACHE_MB={raw!r}; expected positive number or 'auto'."
        ) from exc
    if not math.isfinite(val) or val <= 0.0:
        raise ValueError(
            f"Invalid COASTLINE_ENGRAM_CACHE_MB={raw!r}; expected > 0."
        )
    return val


def _resolve_engram_madv_cap_mb() -> float:
    """Resolve `COASTLINE_ENGRAM_MADV_CAP_MB` (`auto`: 256 MiB on <= 36 GiB Macs, 0 on > 36 GiB)."""
    raw = os.environ.get("COASTLINE_ENGRAM_MADV_CAP_MB")
    if raw is None or raw.strip().lower() in ("", "auto"):
        return 256.0 if get_host_memory_gib() <= 36.0 else 0.0
    try:
        val = float(raw.strip())
    except ValueError as exc:
        raise ValueError(
            f"Invalid COASTLINE_ENGRAM_MADV_CAP_MB={raw!r}; expected non-negative number or 'auto'."
        ) from exc
    if not math.isfinite(val) or val < 0.0:
        raise ValueError(
            f"Invalid COASTLINE_ENGRAM_MADV_CAP_MB={raw!r}; expected >= 0."
        )
    return val


def _resolve_engram_async_batch() -> bool:
    """Return True unless explicitly disabled via `COASTLINE_ENGRAM_ASYNC_BATCH=0`."""
    return _resolve_engram_bool_env("COASTLINE_ENGRAM_ASYNC_BATCH", default=True)


def _resolve_engram_willneed() -> bool:
    """Return True unless explicitly disabled via `COASTLINE_ENGRAM_WILLNEED=0`."""
    return _resolve_engram_bool_env("COASTLINE_ENGRAM_WILLNEED", default=True)


def tail_narrow_enabled() -> bool:
    """Return True when `COASTLINE_TAIL_NARROW=1` (opt-in on Qwen4; default `'0'` after M1 Pro A/B showed T=1 layer-39 MoE path switch slows prefill)."""
    raw = os.environ.get("COASTLINE_TAIL_NARROW", "0").strip().lower()
    return raw in ("1", "true", "yes", "on")


def qwen4_attn_last_only_enabled(hidden_size: int = 2048, head_dim: int = 256) -> bool:
    """Return True when Layer-39 QSA attention should skip Q/SDPA/O for rows `0..T-2` on `last_only=True`.

    Controlled by `COASTLINE_QWEN4_ATTN_LAST_ONLY`:
      - `'1'/'true'/'yes'/'on'` -> enabled for any geometry
      - `'0'/'false'/'no'/'off'` -> disabled
      - unset / `'auto'` -> enabled on full Qwen4-35B-A3B (`hidden_size==2048, head_dim==256`)
        unless `COASTLINE_TAIL_NARROW` is explicitly `'0'`.
    """
    raw = os.environ.get("COASTLINE_QWEN4_ATTN_LAST_ONLY")
    if raw is not None and raw.strip().lower() not in ("", "auto"):
        norm = raw.strip().lower()
        if norm in ("1", "true", "yes", "on"):
            return True
        if norm in ("0", "false", "no", "off"):
            return False
        raise ValueError(
            f"Invalid COASTLINE_QWEN4_ATTN_LAST_ONLY={raw!r}; expected auto, 1/0, true/false, yes/no, or on/off."
        )
    tail_raw = os.environ.get("COASTLINE_TAIL_NARROW")
    if tail_raw is not None and tail_raw.strip().lower() in ("0", "false", "no", "off"):
        return False
    return int(hidden_size) == 2048 and int(head_dim) == 256


def resolve_qwen4_prefill_async_window() -> int:
    """Resolve `COASTLINE_QWEN4_PREFILL_ASYNC_WINDOW` (`0` = blocking per-layer `mx.eval`, `>=1` = sliding async window).

    Defaults to `2` on `> 20 GiB` Macs (+2.0% at 4K prefill) and `1` on `<= 20 GiB` Macs
    to keep transient multi-layer prefill buffers tightly bounded on 16–18 GB systems.
    """
    raw = os.environ.get("COASTLINE_QWEN4_PREFILL_ASYNC_WINDOW")
    if raw is None or raw.strip().lower() in ("", "auto"):
        return 1 if get_host_memory_gib() <= 20.0 else 2
    try:
        val = int(raw.strip())
    except ValueError as exc:
        raise ValueError(
            f"Invalid COASTLINE_QWEN4_PREFILL_ASYNC_WINDOW={raw!r}; expected non-negative integer or auto."
        ) from exc
    if val < 0:
        raise ValueError(f"Invalid COASTLINE_QWEN4_PREFILL_ASYNC_WINDOW={val}; expected >= 0.")
    return val


def _madv_worker_loop(
    q: "queue.Queue[Optional[Tuple[int, List[int]]]]",
    madvise_fn: Any,
    page_size: int,
    gen_box: List[int],
    evicted_box: List[int],
) -> None:
    """Background 1-thread worker issuing `madvise(page, page_size, MADV_DONTNEED)`."""
    ps_c = ctypes.c_size_t(page_size)
    advice_c = ctypes.c_int(_MADV_DONTNEED)
    while True:
        item = q.get()
        try:
            if item is None:
                return
            gen, pages = item
            if gen != gen_box[0]:
                continue
            for page_addr in pages:
                if gen != gen_box[0]:
                    break
                try:
                    rc = int(madvise_fn(ctypes.c_void_p(page_addr), ps_c, advice_c))
                    if rc == 0:
                        evicted_box[0] += 1
                except Exception:
                    pass
        finally:
            q.task_done()


class _MadvWorker:
    """Detached 1-thread `MADV_DONTNEED` worker (holds no reference to owning table)."""

    def __init__(self, madvise_fn: Any, page_size: int) -> None:
        self.q: "queue.Queue[Optional[Tuple[int, List[int]]]]" = queue.Queue()
        self.gen_box: List[int] = [0]
        self.evicted_box: List[int] = [0]
        self._stopped = False
        self.thread = threading.Thread(
            target=_madv_worker_loop,
            args=(self.q, madvise_fn, page_size, self.gen_box, self.evicted_box),
            name="qwen4_engram_madv",
            daemon=True,
        )
        self.thread.start()

    @property
    def evicted_count(self) -> int:
        return int(self.evicted_box[0])

    def enqueue(self, gen: int, pages: List[int]) -> None:
        if not self._stopped and pages:
            self.q.put((gen, pages))

    def wait_idle(self) -> None:
        if not self._stopped:
            self.q.join()

    def stop_and_join(self) -> None:
        if self._stopped:
            return
        self._stopped = True
        self.gen_box[0] += 1
        self.q.put(None)
        if self.thread is not threading.current_thread():
            self.thread.join()


def _shift_right_ignore_eos_np(token_ids: np.ndarray, shift: int, eos_id: int) -> np.ndarray:
    """Bit-exact NumPy mirror of `Qwen4ExpTextNGramEmbedding._shift_right_ignore_eos`."""
    if shift == 0:
        return token_ids
    B, L = token_ids.shape
    pos = np.arange(L, dtype=np.int64)
    eos_pos = np.where(token_ids == eos_id, pos[None, :], -1)
    prev_eos_inc = np.maximum.accumulate(eos_pos, axis=1)
    prev_eos = np.concatenate([np.full((B, 1), -1, dtype=np.int64), prev_eos_inc[:, :-1]], axis=1)
    seg_start = prev_eos + 1
    pos_in_seg = pos[None, :] - seg_start
    src_pos = pos - shift
    gather_pos = np.maximum(src_pos, 0)[None, :]
    shifted = np.take_along_axis(token_ids, np.broadcast_to(gather_pos, (B, L)), axis=1)
    valid = (pos_in_seg >= shift) & (src_pos[None, :] >= 0)
    return np.where(valid, shifted, eos_id)


def compute_engram_indices(
    token_ids: Union[Sequence[int], np.ndarray],
    ngram_ctx: Optional[np.ndarray],
    *,
    layer_multipliers_np: np.ndarray,
    vocab_sizes_np: np.ndarray,
    offsets_np: np.ndarray,
    ngram_size: int = 3,
    heads_per_ngram: int = 8,
    eos_id: int = 248044,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute `(B, T, 16)` Engram row indices & `(B, context_len + T)` history without mutating `ngram_ctx`."""
    ids = np.asarray(token_ids, dtype=np.int64)
    if ids.ndim == 1:
        ids = ids.reshape(1, -1)
    B, T = ids.shape
    context_len = int(ngram_size) - 1
    if ngram_ctx is not None:
        prev_ctx = np.asarray(ngram_ctx, dtype=np.int64)
        if prev_ctx.ndim == 1:
            prev_ctx = prev_ctx.reshape(1, -1)
        if prev_ctx.shape != (B, context_len):
            prev_ctx = np.broadcast_to(prev_ctx.reshape(1, context_len), (B, context_len))
    else:
        prev_ctx = np.full((B, context_len), int(eos_id), dtype=np.int64)

    history = np.concatenate([prev_ctx, ids], axis=-1)
    shifted = [_shift_right_ignore_eos_np(history, s, int(eos_id)) for s in range(int(ngram_size))]
    m = layer_multipliers_np
    blocks = []
    for ng in range(2, int(ngram_size) + 1):
        s0 = (ng - 2) * int(heads_per_ngram)
        s1 = s0 + int(heads_per_ngram)
        mixed = shifted[0] * m[0]
        for pos in range(1, ng):
            mixed = np.bitwise_xor(mixed, shifted[pos] * m[pos])
        vs = vocab_sizes_np[s0:s1].reshape(1, 1, -1)
        off = offsets_np[s0:s1].reshape(1, 1, -1)
        blocks.append(np.mod(mixed[..., None], vs) + off)
    return np.concatenate(blocks, axis=-1)[:, -T:, :], history


def _f32_to_bf16_u16_rne(x_f32: np.ndarray) -> np.ndarray:
    """Round float32 NumPy array to IEEE-754 RNE bfloat16 bit patterns (`uint16`)."""
    arr = np.ascontiguousarray(x_f32, dtype=np.float32)
    u32 = arr.view(np.uint32)
    is_nan = (u32 & np.uint32(0x7FFFFFFF)) > np.uint32(0x7F800000)
    lsb = (u32 >> np.uint32(16)) & np.uint32(1)
    u16 = ((u32 + np.uint32(0x7FFF) + lsb) >> np.uint32(16)).astype(np.uint16)
    if np.any(is_nan):
        u16 = np.where(is_nan, ((u32 >> np.uint32(16)) | np.uint32(0x0040)).astype(np.uint16), u16)
    return np.ascontiguousarray(u16)


class Qwen4Q4_0EngramTable:
    """Zero-duplication Q4_0 Layer-2 Engram backing store (`metal_nocopy`, `cpu_mmap`, or `ssd_stream`)."""

    _SSD_CACHE_SLOTS = 65536  # Legacy 65536 * 72 B = 4.7 MB fixed direct-mapped hot-row cache

    def __init__(self, safetensors_path: str | Path, mode: str = "cpu_mmap") -> None:
        self.path = Path(safetensors_path)
        self.mode = str(mode)
        assert self.mode in ("cpu_mmap", "metal_nocopy", "ssd_stream")
        self.q_packed_mx: Optional[mx.array] = None
        self.scales_mx: Optional[mx.array] = None
        self.q_packed_mm: Optional[np.memmap] = None
        self.scales_mm: Optional[np.memmap] = None
        self._ssd_fd: Optional[int] = None
        self._ssd_pool: Optional[ThreadPoolExecutor] = None
        self._prefetch_pool: Optional[ThreadPoolExecutor] = None
        self._qp_offset: int = 0
        self._sc_offset: int = 0
        self._qp_row_bytes: int = 64
        self._sc_row_bytes: int = 8
        self._num_rows: int = 0
        self._lock = threading.Lock()
        self._io_cv = threading.Condition(self._lock)
        self._active_io: int = 0
        self._closed: bool = False

        # Legacy direct-mapped cache (used when COASTLINE_ENGRAM_OPT=0)
        self._cache_keys: Optional[np.ndarray] = None
        self._cache_qp: Optional[np.ndarray] = None
        self._cache_sc: Optional[np.ndarray] = None

        # Optimized ssd_stream state (4-way cache, RAM scales, 4 KiB F_NOCACHE pread)
        self._engram_opt: bool = _resolve_engram_opt()
        self._ram_scales: bool = False
        self._scales_ram: Optional[np.ndarray] = None
        self._cache4_n_sets: int = 0
        self._cache4_mask: int = 0
        self._cache4_shift: int = 0
        self._cache4_keys: Optional[np.ndarray] = None
        self._cache4_qp: Optional[np.ndarray] = None
        self._cache4_sc: Optional[np.ndarray] = None
        self._cache4_rr: Optional[np.ndarray] = None

        # Single-flight non-blocking prefetch state
        self._in_flight: Dict[int, threading.Event] = {}
        self._prefetch_futures: List[Tuple[Future, List[int], threading.Event]] = []
        self._prefetch_epoch: int = 0
        self._ngram_spec: Optional[Dict[str, Any]] = None

        # cpu_mmap MADV_RANDOM + bounded MADV_DONTNEED RSS cap ring
        self._page_size: int = 16384
        try:
            ps = int(os.sysconf("SC_PAGE_SIZE"))
            if ps > 0:
                self._page_size = ps
        except (ValueError, OSError, AttributeError):
            pass
        self._madv_cap_mb: float = 0.0
        self._madv_max_pages: int = 0
        self._madv_random_applied: bool = False
        self._madv_ring: Optional[np.ndarray] = None
        self._madv_head: int = 0
        self._madv_resident: Set[int] = set()
        self._madv_lock = threading.Lock()
        self._madv_worker: Optional[_MadvWorker] = None
        self._madv_evicted_final: int = 0
        self._madv_willneed_calls: int = 0
        self._qp_base_addr: int = 0
        self._sc_base_addr: int = 0

        if self.mode == "metal_nocopy":
            tensors = mx.load(str(self.path), format="safetensors")
            self.q_packed_mx = tensors["q_packed"]
            self.scales_mx = tensors["scales"]
            self._num_rows = int(self.q_packed_mx.shape[0])
            mx.eval(self.q_packed_mx, self.scales_mx)
        else:
            # Parse safetensors header (0 bytes in Metal buffer tables!)
            with open(self.path, "rb") as f:
                hdr_len = int.from_bytes(f.read(8), "little")
                hdr = json.loads(f.read(hdr_len).decode("utf-8"))
            data_offset = 8 + hdr_len
            qp_info = hdr["q_packed"]
            sc_info = hdr["scales"]
            qp_shape = tuple(int(x) for x in qp_info["shape"])
            sc_shape = tuple(int(x) for x in sc_info["shape"])
            self._num_rows = int(qp_shape[0])
            self._qp_offset = data_offset + int(qp_info["data_offsets"][0])
            self._sc_offset = data_offset + int(sc_info["data_offsets"][0])

            if self.mode == "cpu_mmap":
                self.q_packed_mm = np.memmap(
                    self.path,
                    dtype=np.uint8,
                    mode="r",
                    offset=self._qp_offset,
                    shape=qp_shape,
                )
                self.scales_mm = np.memmap(
                    self.path,
                    dtype=np.float16,
                    mode="r",
                    offset=self._sc_offset,
                    shape=sc_shape,
                )
                self._qp_base_addr = int(self.q_packed_mm.__array_interface__["data"][0])
                self._sc_base_addr = int(self.scales_mm.__array_interface__["data"][0])
                try:
                    self._init_cpu_mmap_madv()
                except Exception:
                    self.close()
                    raise
            else:
                # Direct NVMe SSD streaming with F_NOCACHE (0 GB OS page-cache bloat on 16 GB Macs!)
                fd = os.open(str(self.path), os.O_RDONLY)
                if sys.platform == "darwin":
                    f_nocache = getattr(fcntl, "F_NOCACHE", _DARWIN_F_NOCACHE)
                    try:
                        fcntl.fcntl(fd, f_nocache, 1)
                    except OSError:
                        pass
                    f_rdahead = getattr(fcntl, "F_RDAHEAD", _DARWIN_F_RDAHEAD)
                    try:
                        fcntl.fcntl(fd, f_rdahead, 0)
                    except OSError:
                        pass
                else:
                    if hasattr(fcntl, "F_NOCACHE"):
                        try:
                            fcntl.fcntl(fd, fcntl.F_NOCACHE, 1)
                        except OSError:
                            pass
                    if hasattr(fcntl, "F_RDAHEAD"):
                        try:
                            fcntl.fcntl(fd, fcntl.F_RDAHEAD, 0)
                        except OSError:
                            pass
                self._ssd_fd = fd
                try:
                    if resolve_g13_bool_flag(
                        "COASTLINE_QWEN4_SSD_POOL",
                        default_on_g13=True,
                        detector=lambda: True,
                    ):
                        self._ssd_pool = ThreadPoolExecutor(
                            max_workers=16, thread_name_prefix="qwen4_engram_ssd"
                        )
                    if self._engram_opt:
                        self._ram_scales = _resolve_engram_ram_scales()
                        if self._ram_scales:
                            self._scales_ram = self._load_scales_into_ram(fd, sc_shape)
                        cache_mb = _resolve_engram_cache_mb()
                        target_sets = max(
                            16, int((cache_mb * 1024.0 * 1024.0) // (4 * self._qp_row_bytes))
                        )
                        n_sets = 1 << (target_sets.bit_length() - 1)
                        set_bits = n_sets.bit_length() - 1
                        self._cache4_n_sets = n_sets
                        self._cache4_mask = n_sets - 1
                        self._cache4_shift = max(0, 32 - set_bits)
                        self._cache4_keys = np.full((n_sets, 4), -1, dtype=np.int64)
                        self._cache4_qp = np.empty((n_sets, 4, 4, 16), dtype=np.uint8)
                        self._cache4_sc = (
                            None
                            if self._ram_scales
                            else np.empty((n_sets, 4, 4), dtype=np.float16)
                        )
                        self._cache4_rr = np.zeros(n_sets, dtype=np.uint8)
                    else:
                        self._cache_keys = np.full(self._SSD_CACHE_SLOTS, -1, dtype=np.int64)
                        self._cache_qp = np.empty((self._SSD_CACHE_SLOTS, 4, 16), dtype=np.uint8)
                        self._cache_sc = np.empty((self._SSD_CACHE_SLOTS, 4), dtype=np.float16)
                except Exception:
                    self.close()
                    raise

    def _init_cpu_mmap_madv(self) -> None:
        """Apply Darwin `POSIX_MADV_RANDOM` & start bounded `MADV_DONTNEED` RSS cap ring."""
        cap_mb = _resolve_engram_madv_cap_mb()
        self._madv_cap_mb = cap_mb
        if cap_mb <= 0.0:
            return
        madvise_fn = _get_darwin_madvise()
        if madvise_fn is None:
            return
        assert self.q_packed_mm is not None and self.scales_mm is not None
        ps = self._page_size
        mask = ~(ps - 1)
        ok = True
        for mm in (self.q_packed_mm, self.scales_mm):
            raw_addr = int(mm.__array_interface__["data"][0])
            raw_nbytes = int(mm.nbytes)
            if raw_nbytes <= 0:
                continue
            aligned_start = raw_addr & mask
            aligned_end = (raw_addr + raw_nbytes + ps - 1) & mask
            try:
                rc = int(
                    madvise_fn(
                        ctypes.c_void_p(aligned_start),
                        ctypes.c_size_t(aligned_end - aligned_start),
                        ctypes.c_int(_POSIX_MADV_RANDOM),
                    )
                )
                if rc != 0:
                    ok = False
            except Exception:
                ok = False
        self._madv_random_applied = ok
        max_pages = max(1, int((cap_mb * 1024.0 * 1024.0) // ps))
        self._madv_max_pages = max_pages
        self._madv_ring = np.zeros(max_pages, dtype=np.uint64)
        self._madv_head = 0
        self._madv_resident = set()
        self._madv_worker = _MadvWorker(madvise_fn, ps)

    @property
    def madv_evicted_pages(self) -> int:
        worker = self._madv_worker
        if worker is not None:
            return worker.evicted_count
        return int(self._madv_evicted_final)

    def _madv_wait_idle(self) -> None:
        """Wait for queued background `MADV_DONTNEED` evictions to drain (for deterministic tests)."""
        worker = self._madv_worker
        if worker is not None:
            worker.wait_idle()

    def _unique_pages_for_rows(self, uniq_u64: np.ndarray) -> np.ndarray:
        """Compute sorted unique virtual page addresses touched by unique row IDs."""
        ps = self._page_size
        page_mask = np.uint64(~(ps - 1) & 0xFFFFFFFFFFFFFFFF)
        qp_addr0 = np.uint64(self._qp_base_addr) + uniq_u64 * np.uint64(self._qp_row_bytes)
        qp_p0 = qp_addr0 & page_mask
        qp_p1 = (qp_addr0 + np.uint64(self._qp_row_bytes - 1)) & page_mask
        sc_addr0 = np.uint64(self._sc_base_addr) + uniq_u64 * np.uint64(self._sc_row_bytes)
        sc_p0 = sc_addr0 & page_mask
        sc_p1 = (sc_addr0 + np.uint64(self._sc_row_bytes - 1)) & page_mask

        parts = [qp_p0, sc_p0]
        if bool(np.any(qp_p1 != qp_p0)):
            parts.append(qp_p1[qp_p1 != qp_p0])
        if bool(np.any(sc_p1 != sc_p0)):
            parts.append(sc_p1[sc_p1 != sc_p0])
        return np.unique(np.concatenate(parts))

    def _advise_mmap_willneed(self, unique_pages: np.ndarray) -> int:
        """Issue coalesced Darwin `madvise(..., POSIX_MADV_WILLNEED)` across unique page runs."""
        if unique_pages.size == 0:
            return 0
        madvise_fn = _get_darwin_madvise()
        if madvise_fn is None:
            return 0
        ps = self._page_size
        ps_u64 = np.uint64(ps)
        if unique_pages.size == 1:
            runs = [(int(unique_pages[0]), ps)]
        else:
            diffs = np.diff(unique_pages)
            splits = np.nonzero(diffs != ps_u64)[0] + 1
            starts = np.empty(splits.size + 1, dtype=np.uint64)
            ends = np.empty(splits.size + 1, dtype=np.uint64)
            starts[0] = unique_pages[0]
            starts[1:] = unique_pages[splits]
            ends[:-1] = unique_pages[splits - 1]
            ends[-1] = unique_pages[-1]
            runs = [
                (int(s), int(e - s) + ps)
                for s, e in zip(starts.tolist(), ends.tolist())
            ]
        advice_c = ctypes.c_int(_POSIX_MADV_WILLNEED)
        issued = 0
        for addr, length in runs:
            try:
                madvise_fn(ctypes.c_void_p(addr), ctypes.c_size_t(length), advice_c)
                issued += 1
            except Exception:
                pass
        if issued:
            self._madv_willneed_calls += issued
        return issued

    def _get_or_create_mmap_pool(self) -> Optional[ThreadPoolExecutor]:
        """Lazily allocate worker pool for parallel `cpu_mmap` page faulting."""
        with self._lock:
            if self._closed:
                return None
            if self._ssd_pool is None:
                self._ssd_pool = ThreadPoolExecutor(
                    max_workers=8, thread_name_prefix="qwen4_engram_mmap"
                )
            return self._ssd_pool

    def _record_mmap_pages_precomputed(self, unique_pages: np.ndarray) -> None:
        """Record precomputed sorted unique pages in the bounded `MADV_DONTNEED` ring."""
        if self._madv_worker is None or self._madv_ring is None or unique_pages.size == 0:
            return
        pages_list = unique_pages.tolist()

        with self._madv_lock:
            worker = self._madv_worker
            ring = self._madv_ring
            if self._closed or worker is None or ring is None:
                return
            resident = self._madv_resident
            max_pages = self._madv_max_pages
            head = self._madv_head
            evicted: List[int] = []
            for p in pages_list:
                if p in resident:
                    continue
                old = int(ring[head])
                if old != 0:
                    resident.discard(old)
                    evicted.append(old)
                ring[head] = p
                resident.add(p)
                head += 1
                if head >= max_pages:
                    head = 0
            self._madv_head = head
            if evicted:
                worker.enqueue(worker.gen_box[0], evicted)

    def _record_mmap_pages(self, flat_idx: np.ndarray) -> None:
        """Record touched `cpu_mmap` pages in the bounded ring and evict overflow via `MADV_DONTNEED`."""
        if self._madv_worker is None or self._madv_ring is None or flat_idx.size == 0:
            return
        idx_u64 = np.unique(flat_idx.astype(np.uint64))
        unique_pages = self._unique_pages_for_rows(idx_u64)
        self._record_mmap_pages_precomputed(unique_pages)

    def _load_scales_into_ram(self, fd: int, sc_shape: Tuple[int, ...]) -> np.ndarray:
        """Load the full fp16 `scales` tensor into host RAM via 4 KiB-aligned `F_NOCACHE` pread."""
        sc_total_bytes = int(np.prod(sc_shape)) * 2
        scales_ram = np.empty(sc_shape, dtype=np.float16)
        if sc_total_bytes == 0:
            return scales_ram
        dst = memoryview(scales_ram).cast("B")
        chunk_bytes = 16 * 1024 * 1024  # 16 MiB (multiple of 4096)
        copied = 0
        file_pos = self._sc_offset
        while copied < sc_total_bytes:
            want = min(chunk_bytes, sc_total_bytes - copied)
            sec_off = file_pos & ~4095
            delta = file_pos - sec_off
            sec_len = (delta + want + 4095) & ~4095
            raw = os.pread(fd, sec_len, sec_off)
            if len(raw) < delta + want:
                raise OSError(
                    f"Short SSD Engram pread while loading RAM scales at offset {file_pos}: "
                    f"got {max(0, len(raw) - delta)}/{want}B"
                )
            dst[copied : copied + want] = raw[delta : delta + want]
            copied += want
            file_pos += want
        return scales_ram

    def bind_ngram_spec(
        self,
        *,
        layer_multipliers_np: np.ndarray,
        vocab_sizes_np: np.ndarray,
        offsets_np: np.ndarray,
        ngram_size: int = 3,
        heads_per_ngram: int = 8,
        eos_id: int = 248044,
    ) -> None:
        """Bind Layer-2 PLE n-gram hashing parameters so `prefetch_tokens_async` can compute row indices."""
        self._ngram_spec = {
            "layer_multipliers_np": np.asarray(layer_multipliers_np, dtype=np.int64),
            "vocab_sizes_np": np.asarray(vocab_sizes_np, dtype=np.int64),
            "offsets_np": np.asarray(offsets_np, dtype=np.int64),
            "ngram_size": int(ngram_size),
            "heads_per_ngram": int(heads_per_ngram),
            "eos_id": int(eos_id),
        }

    def bind_ple_layer(self, ple_layer: Any) -> None:
        """Bind n-gram hash parameters directly from a loaded `Qwen4PLELayer`."""
        m = getattr(ple_layer, "layer_multipliers_np", None)
        vs = getattr(ple_layer, "vocab_sizes_np", None)
        off = getattr(ple_layer, "offsets_np", None)
        if m is None or vs is None or off is None:
            return
        self.bind_ngram_spec(
            layer_multipliers_np=m,
            vocab_sizes_np=vs,
            offsets_np=off,
            ngram_size=int(getattr(ple_layer, "ngram_size", 3)),
            heads_per_ngram=int(getattr(ple_layer, "heads_per_ngram", 8)),
            eos_id=int(getattr(ple_layer, "eos_id", 248044)),
        )

    def has_ngram_spec(self) -> bool:
        return self._ngram_spec is not None

    def close(self) -> None:
        lock = getattr(self, "_lock", None)
        madv_lock = getattr(self, "_madv_lock", None)
        madv_worker: Optional[_MadvWorker] = None
        ssd_pool: Optional[ThreadPoolExecutor] = None
        prefetch_pool: Optional[ThreadPoolExecutor] = None

        # 1. Mark closed & invalidate madv generation before waiting on workers.
        if madv_lock is not None:
            with madv_lock:
                self._closed = True
                madv_worker = self._madv_worker
                self._madv_worker = None
                if madv_worker is not None:
                    madv_worker.gen_box[0] += 1

        if lock is not None:
            with lock:
                self._closed = True
                self._prefetch_epoch += 1
                self._cancel_pending_prefetch_locked()
                # Wait for any active lock-free pread/mmap-touch I/O to finish before shutdown/unmap.
                io_cv = getattr(self, "_io_cv", None)
                if io_cv is not None:
                    while getattr(self, "_active_io", 0) > 0:
                        io_cv.wait()
                ssd_pool = self._ssd_pool
                self._ssd_pool = None
                prefetch_pool = self._prefetch_pool
                self._prefetch_pool = None
        else:
            self._closed = True

        # 2. Join ALL background worker threads BEFORE closing fd or unmapping mmap!
        if prefetch_pool is not None:
            try:
                prefetch_pool.shutdown(wait=True)
            except Exception:
                pass
        if ssd_pool is not None:
            try:
                ssd_pool.shutdown(wait=True)
            except Exception:
                pass
        if madv_worker is not None:
            try:
                madv_worker.stop_and_join()
                self._madv_evicted_final = madv_worker.evicted_count
            except Exception:
                pass

        # 3. Safe to close fd and unmap memmaps now that zero workers can touch them.
        if lock is not None:
            lock.acquire()
        try:
            if self._ssd_fd is not None:
                try:
                    os.close(self._ssd_fd)
                except OSError:
                    pass
                self._ssd_fd = None
            for mm_attr in ("q_packed_mm", "scales_mm"):
                mm = getattr(self, mm_attr, None)
                if mm is not None:
                    try:
                        raw_mm = getattr(mm, "_mmap", None)
                        if raw_mm is not None:
                            raw_mm.close()
                    except Exception:
                        pass
                    setattr(self, mm_attr, None)
            self._scales_ram = None
            self._cache4_keys = None
            self._cache4_qp = None
            self._cache4_sc = None
            self._cache4_rr = None
            self._cache_keys = None
            self._cache_qp = None
            self._cache_sc = None
            self._madv_ring = None
            madv_res = getattr(self, "_madv_resident", None)
            if madv_res is not None:
                madv_res.clear()
        finally:
            if lock is not None:
                lock.release()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    @staticmethod
    def _aligned_pread(fd: int, size: int, offset: int) -> bytes:
        """4 KiB sector-aligned `os.pread` for macOS APFS `F_NOCACHE` Direct-DMA."""
        sec_off = offset & ~4095
        delta = offset - sec_off
        sec_len = (delta + size + 4095) & ~4095
        raw = os.pread(fd, sec_len, sec_off)
        return raw[delta : delta + size]

    @staticmethod
    def _decode_ssd_row_qp(q_buf: bytes, qp_rb: int, row_idx: int) -> np.ndarray:
        if len(q_buf) != qp_rb:
            raise OSError(
                f"Short SSD Engram pread for row {row_idx}: q_packed={len(q_buf)}/{qp_rb}B"
            )
        return np.frombuffer(q_buf, dtype=np.uint8).reshape(4, 16)

    @staticmethod
    def _decode_ssd_row_pair(
        q_buf: bytes, s_buf: bytes, qp_rb: int, sc_rb: int, row_idx: int
    ) -> Tuple[np.ndarray, np.ndarray]:
        if len(q_buf) != qp_rb or len(s_buf) != sc_rb:
            raise OSError(
                f"Short SSD Engram pread for row {row_idx}: "
                f"q_packed={len(q_buf)}/{qp_rb}B, scales={len(s_buf)}/{sc_rb}B"
            )
        return (
            np.frombuffer(q_buf, dtype=np.uint8).reshape(4, 16),
            np.frombuffer(s_buf, dtype=np.float16),
        )

    def _cache4_set_indices(self, rows: np.ndarray) -> np.ndarray:
        """Vectorized Fibonacci/multiplicative set hash `(row * 2654435761) >> shift & mask`."""
        h = (rows.astype(np.uint64) * np.uint64(_ENGRAM_HASH_MULT)) >> np.uint64(self._cache4_shift)
        return (h & np.uint64(self._cache4_mask)).astype(np.intp)

    def _cache4_insert_locked(
        self, row: int, q_arr: np.ndarray, s_arr: Optional[np.ndarray]
    ) -> None:
        assert self._cache4_keys is not None and self._cache4_qp is not None and self._cache4_rr is not None
        s_idx = ((int(row) * _ENGRAM_HASH_MULT) >> self._cache4_shift) & self._cache4_mask
        keys_row = self._cache4_keys[s_idx]
        # Update in-place if already resident (prevents duplicate entries across ways).
        for w in range(4):
            if int(keys_row[w]) == row:
                self._cache4_qp[s_idx, w] = q_arr
                if self._cache4_sc is not None and s_arr is not None:
                    self._cache4_sc[s_idx, w] = s_arr
                return
        # Prefer an empty (-1) way first, then round-robin victim way.
        way = -1
        for w in range(4):
            if int(keys_row[w]) < 0:
                way = w
                break
        if way < 0:
            way = int(self._cache4_rr[s_idx])
            self._cache4_rr[s_idx] = (way + 1) & 3
        self._cache4_qp[s_idx, way] = q_arr
        if self._cache4_sc is not None and s_arr is not None:
            self._cache4_sc[s_idx, way] = s_arr
        keys_row[way] = row

    def _cancel_pending_prefetch_locked(self) -> None:
        """Cancel queued (not-yet-running) prefetch futures and release their `_in_flight` markers."""
        remaining: List[Tuple[Future, List[int], threading.Event]] = []
        for fut, rows_chunk, ev in self._prefetch_futures:
            if fut.done():
                continue
            if fut.cancel():
                for r in rows_chunk:
                    if self._in_flight.get(r) is ev:
                        self._in_flight.pop(r, None)
                ev.set()
            else:
                remaining.append((fut, rows_chunk, ev))
        self._prefetch_futures = remaining

    def clear_pending_prefetch(self) -> None:
        """Cancel any unstarted background Engram prefetch jobs and bump prefetch epoch."""
        with self._lock:
            self._prefetch_epoch += 1
            self._cancel_pending_prefetch_locked()

    def wait_prefetch_idle(self, timeout: Optional[float] = None) -> None:
        """Wait for currently queued background prefetch jobs to finish."""
        with self._lock:
            futs = [item[0] for item in self._prefetch_futures]
        for fut in futs:
            try:
                fut.result(timeout=timeout)
            except Exception:
                pass

    def _get_prefetch_pool_locked(self) -> ThreadPoolExecutor:
        if self._ssd_pool is not None:
            return self._ssd_pool
        if self._prefetch_pool is None:
            self._prefetch_pool = ThreadPoolExecutor(
                max_workers=4, thread_name_prefix="qwen4_engram_pf"
            )
        return self._prefetch_pool

    def _run_ssd_prefetch_chunk(
        self, rows_chunk: List[int], ev: threading.Event, epoch: int
    ) -> None:
        fetched: List[Tuple[int, np.ndarray, Optional[np.ndarray]]] = []
        entered_io = False
        try:
            with self._lock:
                if self._closed or self._ssd_fd is None or self._prefetch_epoch != epoch:
                    return
                self._active_io += 1
                entered_io = True
                fd = self._ssd_fd
                qp_base = self._qp_offset
                sc_base = self._sc_offset
                qp_rb = self._qp_row_bytes
                sc_rb = self._sc_row_bytes
                use_ram_scales = self._scales_ram is not None

            aligned_pread = self._aligned_pread
            decode_qp = self._decode_ssd_row_qp
            decode_pair = self._decode_ssd_row_pair
            for r in rows_chunk:
                if self._closed or self._prefetch_epoch != epoch:
                    break
                try:
                    q_buf = aligned_pread(fd, qp_rb, qp_base + r * qp_rb)
                    if use_ram_scales:
                        q_arr = decode_qp(q_buf, qp_rb, r)
                        fetched.append((r, q_arr, None))
                    else:
                        s_buf = aligned_pread(fd, sc_rb, sc_base + r * sc_rb)
                        q_arr, s_arr = decode_pair(q_buf, s_buf, qp_rb, sc_rb, r)
                        fetched.append((r, q_arr, s_arr))
                except OSError:
                    # Best-effort prefetch: let foreground read surface I/O errors cleanly.
                    continue
        finally:
            with self._lock:
                if not self._closed and self._cache4_keys is not None:
                    for r, q_arr, s_arr in fetched:
                        self._cache4_insert_locked(r, q_arr, s_arr)
                for r in rows_chunk:
                    if self._in_flight.get(r) is ev:
                        self._in_flight.pop(r, None)
                if entered_io:
                    self._active_io -= 1
                    if self._active_io == 0:
                        self._io_cv.notify_all()
            ev.set()

    def _run_mmap_prefetch_chunk(
        self, rows_chunk: List[int], ev: threading.Event, epoch: int
    ) -> None:
        touched_rows: List[int] = []
        entered_io = False
        try:
            with self._lock:
                if (
                    self._closed
                    or self.q_packed_mm is None
                    or self.scales_mm is None
                    or self._prefetch_epoch != epoch
                ):
                    return
                self._active_io += 1
                entered_io = True
                qp_mm = self.q_packed_mm
                sc_mm = self.scales_mm

            for r in rows_chunk:
                if self._closed or self._prefetch_epoch != epoch:
                    break
                # Touch first & last byte of each row to fault both pages if row straddles a boundary.
                _ = int(qp_mm[r, 0, 0]) + int(qp_mm[r, 3, 15])
                _ = int(sc_mm[r, 0].view(np.uint16)) + int(sc_mm[r, 3].view(np.uint16))
                touched_rows.append(r)
            if touched_rows and not self._closed:
                self._record_mmap_pages(np.asarray(touched_rows, dtype=np.int64))
        except Exception:
            pass
        finally:
            with self._lock:
                for r in rows_chunk:
                    if self._in_flight.get(r) is ev:
                        self._in_flight.pop(r, None)
                if entered_io:
                    self._active_io -= 1
                    if self._active_io == 0:
                        self._io_cv.notify_all()
            ev.set()

    def prefetch_rows_async(self, row_indices: np.ndarray) -> None:
        """Submit non-blocking single-flight background reads/page-touches for raw Engram row indices."""
        if self.mode == "metal_nocopy" or self._closed:
            return
        flat = np.unique(np.asarray(row_indices, dtype=np.int64).reshape(-1))
        if flat.size == 0:
            return
        if self._num_rows > 0:
            flat = flat[(flat >= 0) & (flat < self._num_rows)]
            if flat.size == 0:
                return

        if self.mode == "ssd_stream":
            if not self._engram_opt:
                return
            with self._lock:
                if self._closed or self._ssd_fd is None or self._cache4_keys is None:
                    return
                # Prune completed futures lazily.
                if len(self._prefetch_futures) > 64:
                    self._prefetch_futures = [
                        item for item in self._prefetch_futures if not item[0].done()
                    ]
                set_idx = self._cache4_set_indices(flat)
                hits = np.any(self._cache4_keys[set_idx] == flat[:, None], axis=1)
                misses = flat[~hits]
                if misses.size == 0:
                    return
                to_fetch = [int(r) for r in misses.tolist() if int(r) not in self._in_flight]
                if not to_fetch:
                    return
                pool = self._get_prefetch_pool_locked()
                epoch = self._prefetch_epoch
                n_chunks = min(4, len(to_fetch)) if len(to_fetch) > 8 else 1
                chunks = [to_fetch[i::n_chunks] for i in range(n_chunks)]
                for chunk in chunks:
                    if not chunk:
                        continue
                    ev = threading.Event()
                    for r in chunk:
                        self._in_flight[r] = ev
                    try:
                        fut = pool.submit(self._run_ssd_prefetch_chunk, chunk, ev, epoch)
                        self._prefetch_futures.append((fut, chunk, ev))
                    except RuntimeError:
                        for r in chunk:
                            if self._in_flight.get(r) is ev:
                                self._in_flight.pop(r, None)
                        ev.set()
        elif self.mode == "cpu_mmap":
            with self._lock:
                if self._closed or self.q_packed_mm is None or self.scales_mm is None:
                    return
                if len(self._prefetch_futures) > 64:
                    self._prefetch_futures = [
                        item for item in self._prefetch_futures if not item[0].done()
                    ]
                to_fetch = [int(r) for r in flat.tolist() if int(r) not in self._in_flight]
                if not to_fetch:
                    return
                pool = self._get_prefetch_pool_locked()
                epoch = self._prefetch_epoch
                n_chunks = min(4, len(to_fetch)) if len(to_fetch) > 16 else 1
                chunks = [to_fetch[i::n_chunks] for i in range(n_chunks)]
                for chunk in chunks:
                    if not chunk:
                        continue
                    ev = threading.Event()
                    for r in chunk:
                        self._in_flight[r] = ev
                    try:
                        fut = pool.submit(self._run_mmap_prefetch_chunk, chunk, ev, epoch)
                        self._prefetch_futures.append((fut, chunk, ev))
                    except RuntimeError:
                        for r in chunk:
                            if self._in_flight.get(r) is ev:
                                self._in_flight.pop(r, None)
                        ev.set()

    def prefetch_tokens_async(
        self,
        token_ids: Sequence[int],
        ngram_ctx: Optional[np.ndarray] = None,
        *,
        ple_layer: Optional[Any] = None,
    ) -> None:
        """Compute exact next n-gram Engram row indices without mutating `ngram_ctx` and prefetch async."""
        if self.mode == "metal_nocopy" or self._closed or len(token_ids) == 0:
            return
        if self.mode == "ssd_stream" and not self._engram_opt:
            return
        if self._ngram_spec is None and ple_layer is not None:
            self.bind_ple_layer(ple_layer)
        spec = self._ngram_spec
        if spec is None:
            return
        indices, _ = compute_engram_indices(
            token_ids,
            ngram_ctx,
            layer_multipliers_np=spec["layer_multipliers_np"],
            vocab_sizes_np=spec["vocab_sizes_np"],
            offsets_np=spec["offsets_np"],
            ngram_size=spec["ngram_size"],
            heads_per_ngram=spec["heads_per_ngram"],
            eos_id=spec["eos_id"],
        )
        self.prefetch_rows_async(indices)

    def _read_ssd_rows_legacy(self, flat_idx: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Legacy 4.7 MB direct-mapped 2-pread path (`COASTLINE_ENGRAM_OPT=0`)."""
        flat_idx = np.asarray(flat_idx, dtype=np.int64).reshape(-1)
        with self._lock:
            if self._closed or self._ssd_fd is None:
                raise RuntimeError("Qwen4Q4_0EngramTable SSD descriptor is closed.")
            assert (
                self._cache_keys is not None
                and self._cache_qp is not None
                and self._cache_sc is not None
            )
            n = int(flat_idx.shape[0])
            if n == 0:
                return np.empty((0, 4, 16), dtype=np.uint8), np.empty((0, 4), dtype=np.float16)
            mask = self._SSD_CACHE_SLOTS - 1
            slots = flat_idx & mask
            hits = self._cache_keys[slots] == flat_idx

            if bool(np.all(hits)):
                p_sel = np.ascontiguousarray(self._cache_qp[slots])  # (N, 4, 16) uint8
                s_sel = np.ascontiguousarray(self._cache_sc[slots])  # (N, 4) fp16
                return p_sel, s_sel

            # Copy cache hits into request-owned buffers BEFORE any miss can evict a colliding slot.
            p_sel = np.empty((n, 4, 16), dtype=np.uint8)
            s_sel = np.empty((n, 4), dtype=np.float16)
            if bool(np.any(hits)):
                hit_slots = slots[hits]
                p_sel[hits] = self._cache_qp[hit_slots]
                s_sel[hits] = self._cache_sc[hit_slots]

            miss_pos = np.flatnonzero(~hits)
            miss_rows, miss_inv = np.unique(flat_idx[miss_pos], return_inverse=True)
            n_m = int(miss_rows.shape[0])
            miss_qp = np.empty((n_m, 4, 16), dtype=np.uint8)
            miss_sc = np.empty((n_m, 4), dtype=np.float16)

            fd = self._ssd_fd
            qp_base = self._qp_offset
            sc_base = self._sc_offset
            qp_rb = self._qp_row_bytes
            sc_rb = self._sc_row_bytes
            ck = self._cache_keys
            cqp = self._cache_qp
            csc = self._cache_sc
            rows_list = miss_rows.tolist()
            decode_pair = self._decode_ssd_row_pair

            if self._ssd_pool is not None and n_m >= 2:
                if n_m <= 32:
                    reqs = [(qp_rb, qp_base + r * qp_rb) for r in rows_list] + [
                        (sc_rb, sc_base + r * sc_rb) for r in rows_list
                    ]
                    bufs = list(self._ssd_pool.map(lambda p: os.pread(fd, p[0], p[1]), reqs))
                    for idx_r, r in enumerate(rows_list):
                        q_arr, s_arr = decode_pair(bufs[idx_r], bufs[n_m + idx_r], qp_rb, sc_rb, r)
                        miss_qp[idx_r] = q_arr
                        miss_sc[idx_r] = s_arr
                        sl = r & mask
                        cqp[sl] = q_arr
                        csc[sl] = s_arr
                        ck[sl] = r
                else:
                    n_workers = 16
                    indexed_rows = list(enumerate(rows_list))
                    chunks = [indexed_rows[i::n_workers] for i in range(n_workers)]

                    def _fetch_chunk(chunk: List[Tuple[int, int]]) -> List[Tuple[int, int, bytes, bytes]]:
                        out = []
                        for idx_r, r in chunk:
                            out.append((idx_r, r, os.pread(fd, qp_rb, qp_base + r * qp_rb), os.pread(fd, sc_rb, sc_base + r * sc_rb)))
                        return out

                    for batch in self._ssd_pool.map(_fetch_chunk, chunks):
                        for idx_r, r, q_buf, s_buf in batch:
                            q_arr, s_arr = decode_pair(q_buf, s_buf, qp_rb, sc_rb, r)
                            miss_qp[idx_r] = q_arr
                            miss_sc[idx_r] = s_arr
                            sl = r & mask
                            cqp[sl] = q_arr
                            csc[sl] = s_arr
                            ck[sl] = r
            elif n_m >= 8:
                n_workers = 8
                indexed_rows = list(enumerate(rows_list))
                chunks = [indexed_rows[i::n_workers] for i in range(n_workers)]

                def _fetch_chunk(chunk: List[Tuple[int, int]]) -> List[Tuple[int, int, bytes, bytes]]:
                    out = []
                    for idx_r, r in chunk:
                        out.append((idx_r, r, os.pread(fd, qp_rb, qp_base + r * qp_rb), os.pread(fd, sc_rb, sc_base + r * sc_rb)))
                    return out

                with ThreadPoolExecutor(max_workers=n_workers) as ex:
                    for batch in ex.map(_fetch_chunk, chunks):
                        for idx_r, r, q_buf, s_buf in batch:
                            q_arr, s_arr = decode_pair(q_buf, s_buf, qp_rb, sc_rb, r)
                            miss_qp[idx_r] = q_arr
                            miss_sc[idx_r] = s_arr
                            sl = r & mask
                            cqp[sl] = q_arr
                            csc[sl] = s_arr
                            ck[sl] = r
            else:
                for idx_r, r in enumerate(rows_list):
                    q_buf = os.pread(fd, qp_rb, qp_base + r * qp_rb)
                    s_buf = os.pread(fd, sc_rb, sc_base + r * sc_rb)
                    q_arr, s_arr = decode_pair(q_buf, s_buf, qp_rb, sc_rb, r)
                    miss_qp[idx_r] = q_arr
                    miss_sc[idx_r] = s_arr
                    sl = r & mask
                    cqp[sl] = q_arr
                    csc[sl] = s_arr
                    ck[sl] = r

            p_sel[miss_pos] = miss_qp[miss_inv]
            s_sel[miss_pos] = miss_sc[miss_inv]
            return p_sel, s_sel

    def _read_ssd_rows_opt(self, flat_idx: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Optimized 4-way set-associative cache + RAM scales + 4 KiB `F_NOCACHE` pread + prefetch join."""
        flat_idx = np.asarray(flat_idx, dtype=np.int64).reshape(-1)
        n = int(flat_idx.shape[0])
        if n == 0:
            return np.empty((0, 4, 16), dtype=np.uint8), np.empty((0, 4), dtype=np.float16)

        set_idx = self._cache4_set_indices(flat_idx)
        p_sel = np.empty((n, 4, 16), dtype=np.uint8)
        s_sel: Optional[np.ndarray] = None
        wait_events: Set[threading.Event] = set()
        miss_pos: np.ndarray = np.empty((0,), dtype=np.intp)
        miss_rows: np.ndarray = np.empty((0,), dtype=np.int64)
        miss_inv: np.ndarray = np.empty((0,), dtype=np.intp)
        fd: int = -1
        pool: Optional[ThreadPoolExecutor] = None
        use_ram_scales: bool = False
        qp_base: int = 0
        sc_base: int = 0
        qp_rb: int = 64
        sc_rb: int = 8

        # Phase 1: Check 4-way cache under lock & copy hits into request-owned buffers.
        with self._lock:
            if self._closed or self._ssd_fd is None:
                raise RuntimeError("Qwen4Q4_0EngramTable SSD descriptor is closed.")
            assert self._cache4_keys is not None and self._cache4_qp is not None
            scales_ram = self._scales_ram
            if scales_ram is not None:
                s_sel = np.ascontiguousarray(scales_ram[flat_idx])
            else:
                s_sel = np.empty((n, 4), dtype=np.float16)

            cand_keys = self._cache4_keys[set_idx]      # (n, 4)
            eq = cand_keys == flat_idx[:, None]         # (n, 4)
            hits = np.any(eq, axis=1)                   # (n,)

            if bool(np.all(hits)):
                hit_ways = np.argmax(eq, axis=1)
                p_sel = np.ascontiguousarray(self._cache4_qp[set_idx, hit_ways])
                if scales_ram is None:
                    assert self._cache4_sc is not None
                    s_sel = np.ascontiguousarray(self._cache4_sc[set_idx, hit_ways])
                return p_sel, s_sel

            if bool(np.any(hits)):
                hit_sets = set_idx[hits]
                hit_ways = np.argmax(eq[hits], axis=1)
                p_sel[hits] = self._cache4_qp[hit_sets, hit_ways]
                if scales_ram is None:
                    assert self._cache4_sc is not None
                    s_sel[hits] = self._cache4_sc[hit_sets, hit_ways]

            miss_pos = np.flatnonzero(~hits)
            if self._in_flight:
                for r in np.unique(flat_idx[miss_pos]).tolist():
                    ev = self._in_flight.get(int(r))
                    if ev is not None:
                        wait_events.add(ev)

            if not wait_events:
                miss_rows, miss_inv = np.unique(flat_idx[miss_pos], return_inverse=True)
                self._active_io += 1
                fd = self._ssd_fd
                pool = self._ssd_pool
                use_ram_scales = scales_ram is not None
                qp_base = self._qp_offset
                sc_base = self._sc_offset
                qp_rb = self._qp_row_bytes
                sc_rb = self._sc_row_bytes

        # Phase 2 & 3 (only if missed rows are in-flight from prefetch): wait outside lock, then re-check.
        if wait_events:
            for ev in wait_events:
                ev.wait(timeout=0.05)
            with self._lock:
                if self._closed or self._ssd_fd is None:
                    raise RuntimeError("Qwen4Q4_0EngramTable SSD descriptor is closed.")
                assert self._cache4_keys is not None and self._cache4_qp is not None
                scales_ram = self._scales_ram
                if miss_pos.size > 0:
                    rem_rows = flat_idx[miss_pos]
                    rem_sets = set_idx[miss_pos]
                    rem_eq = self._cache4_keys[rem_sets] == rem_rows[:, None]
                    re_hits = np.any(rem_eq, axis=1)
                    if bool(np.any(re_hits)):
                        rh_pos = miss_pos[re_hits]
                        rh_sets = rem_sets[re_hits]
                        rh_ways = np.argmax(rem_eq[re_hits], axis=1)
                        p_sel[rh_pos] = self._cache4_qp[rh_sets, rh_ways]
                        if scales_ram is None:
                            assert self._cache4_sc is not None and s_sel is not None
                            s_sel[rh_pos] = self._cache4_sc[rh_sets, rh_ways]
                        miss_pos = miss_pos[~re_hits]
                if miss_pos.size == 0:
                    assert s_sel is not None
                    return p_sel, s_sel

                miss_rows, miss_inv = np.unique(flat_idx[miss_pos], return_inverse=True)
                self._active_io += 1
                fd = self._ssd_fd
                pool = self._ssd_pool
                use_ram_scales = scales_ram is not None
                qp_base = self._qp_offset
                sc_base = self._sc_offset
                qp_rb = self._qp_row_bytes
                sc_rb = self._sc_row_bytes

        # Phase 4: Perform 4 KiB sector-aligned `os.pread` OUTSIDE `_lock`.
        n_m = int(miss_rows.shape[0])
        miss_qp = np.empty((n_m, 4, 16), dtype=np.uint8)
        miss_sc: Optional[np.ndarray] = None if use_ram_scales else np.empty((n_m, 4), dtype=np.float16)
        rows_list = miss_rows.tolist()
        aligned_pread = self._aligned_pread
        decode_qp = self._decode_ssd_row_qp
        decode_pair = self._decode_ssd_row_pair
        io_ok = False
        try:
            if use_ram_scales:
                # RAM-resident scales: strictly 1 aligned pread per missed row (2x lower NVMe IOPS!)
                if pool is not None and n_m >= 2:
                    if n_m <= 32:
                        reqs = [(qp_rb, qp_base + r * qp_rb) for r in rows_list]
                        bufs = list(pool.map(lambda p: aligned_pread(fd, p[0], p[1]), reqs))
                        for idx_r, r in enumerate(rows_list):
                            miss_qp[idx_r] = decode_qp(bufs[idx_r], qp_rb, r)
                    else:
                        n_workers = 16
                        indexed_rows = list(enumerate(rows_list))
                        chunks = [indexed_rows[i::n_workers] for i in range(n_workers)]

                        def _fetch_qp_chunk(chunk: List[Tuple[int, int]]) -> List[Tuple[int, int, bytes]]:
                            return [
                                (idx_r, r, aligned_pread(fd, qp_rb, qp_base + r * qp_rb))
                                for idx_r, r in chunk
                            ]

                        for batch in pool.map(_fetch_qp_chunk, chunks):
                            for idx_r, r, q_buf in batch:
                                miss_qp[idx_r] = decode_qp(q_buf, qp_rb, r)
                elif n_m >= 8:
                    n_workers = 8
                    indexed_rows = list(enumerate(rows_list))
                    chunks = [indexed_rows[i::n_workers] for i in range(n_workers)]

                    def _fetch_qp_chunk(chunk: List[Tuple[int, int]]) -> List[Tuple[int, int, bytes]]:
                        return [
                            (idx_r, r, aligned_pread(fd, qp_rb, qp_base + r * qp_rb))
                            for idx_r, r in chunk
                        ]

                    with ThreadPoolExecutor(max_workers=n_workers) as ex:
                        for batch in ex.map(_fetch_qp_chunk, chunks):
                            for idx_r, r, q_buf in batch:
                                miss_qp[idx_r] = decode_qp(q_buf, qp_rb, r)
                else:
                    for idx_r, r in enumerate(rows_list):
                        q_buf = aligned_pread(fd, qp_rb, qp_base + r * qp_rb)
                        miss_qp[idx_r] = decode_qp(q_buf, qp_rb, r)
            else:
                assert miss_sc is not None
                if pool is not None and n_m >= 2:
                    if n_m <= 32:
                        reqs = [(qp_rb, qp_base + r * qp_rb) for r in rows_list] + [
                            (sc_rb, sc_base + r * sc_rb) for r in rows_list
                        ]
                        bufs = list(pool.map(lambda p: aligned_pread(fd, p[0], p[1]), reqs))
                        for idx_r, r in enumerate(rows_list):
                            q_arr, s_arr = decode_pair(bufs[idx_r], bufs[n_m + idx_r], qp_rb, sc_rb, r)
                            miss_qp[idx_r] = q_arr
                            miss_sc[idx_r] = s_arr
                    else:
                        n_workers = 16
                        indexed_rows = list(enumerate(rows_list))
                        chunks = [indexed_rows[i::n_workers] for i in range(n_workers)]

                        def _fetch_pair_chunk(
                            chunk: List[Tuple[int, int]]
                        ) -> List[Tuple[int, int, bytes, bytes]]:
                            return [
                                (
                                    idx_r,
                                    r,
                                    aligned_pread(fd, qp_rb, qp_base + r * qp_rb),
                                    aligned_pread(fd, sc_rb, sc_base + r * sc_rb),
                                )
                                for idx_r, r in chunk
                            ]

                        for batch in pool.map(_fetch_pair_chunk, chunks):
                            for idx_r, r, q_buf, s_buf in batch:
                                q_arr, s_arr = decode_pair(q_buf, s_buf, qp_rb, sc_rb, r)
                                miss_qp[idx_r] = q_arr
                                miss_sc[idx_r] = s_arr
                elif n_m >= 8:
                    n_workers = 8
                    indexed_rows = list(enumerate(rows_list))
                    chunks = [indexed_rows[i::n_workers] for i in range(n_workers)]

                    def _fetch_pair_chunk(
                        chunk: List[Tuple[int, int]]
                    ) -> List[Tuple[int, int, bytes, bytes]]:
                        return [
                            (
                                idx_r,
                                r,
                                aligned_pread(fd, qp_rb, qp_base + r * qp_rb),
                                aligned_pread(fd, sc_rb, sc_base + r * sc_rb),
                            )
                            for idx_r, r in chunk
                        ]

                    with ThreadPoolExecutor(max_workers=n_workers) as ex:
                        for batch in ex.map(_fetch_pair_chunk, chunks):
                            for idx_r, r, q_buf, s_buf in batch:
                                q_arr, s_arr = decode_pair(q_buf, s_buf, qp_rb, sc_rb, r)
                                miss_qp[idx_r] = q_arr
                                miss_sc[idx_r] = s_arr
                else:
                    for idx_r, r in enumerate(rows_list):
                        q_buf = aligned_pread(fd, qp_rb, qp_base + r * qp_rb)
                        s_buf = aligned_pread(fd, sc_rb, sc_base + r * sc_rb)
                        q_arr, s_arr = decode_pair(q_buf, s_buf, qp_rb, sc_rb, r)
                        miss_qp[idx_r] = q_arr
                        miss_sc[idx_r] = s_arr
            io_ok = True
        finally:
            with self._lock:
                if io_ok and not self._closed and self._cache4_keys is not None:
                    for idx_r, r in enumerate(rows_list):
                        self._cache4_insert_locked(
                            r, miss_qp[idx_r], None if miss_sc is None else miss_sc[idx_r]
                        )
                self._active_io -= 1
                if self._active_io == 0:
                    self._io_cv.notify_all()

        assert s_sel is not None
        p_sel[miss_pos] = miss_qp[miss_inv]
        if miss_sc is not None:
            s_sel[miss_pos] = miss_sc[miss_inv]
        return p_sel, s_sel

    def _read_ssd_rows(self, flat_idx: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        if self._engram_opt:
            return self._read_ssd_rows_opt(flat_idx)
        return self._read_ssd_rows_legacy(flat_idx)

    def lookup_rows(self, flat_idx: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Thread-safe raw Q4_0 row lookup `(N,) int64 -> ((N, 4, 16) uint8, (N, 4) fp16)`."""
        flat_idx = np.asarray(flat_idx, dtype=np.int64).reshape(-1)
        if self.mode == "cpu_mmap":
            if flat_idx.size == 0:
                return np.empty((0, 4, 16), dtype=np.uint8), np.empty((0, 4), dtype=np.float16)
            with self._lock:
                if self._closed or self.q_packed_mm is None or self.scales_mm is None:
                    raise RuntimeError("Qwen4Q4_0EngramTable cpu_mmap mapping is closed.")
                self._active_io += 1
                qp_mm = self.q_packed_mm
                sc_mm = self.scales_mm
            try:
                if flat_idx.size >= 16 and _resolve_engram_willneed():
                    uniq_rows, inv = np.unique(flat_idx, return_inverse=True)
                    unique_pages = self._unique_pages_for_rows(uniq_rows.astype(np.uint64))
                    self._advise_mmap_willneed(unique_pages)
                    n_uniq = int(uniq_rows.size)
                    if n_uniq >= 256:
                        pool = self._get_or_create_mmap_pool()
                    else:
                        pool = None
                    if pool is not None:
                        n_workers = min(8, (n_uniq + 63) // 64)
                        uniq_qp = np.empty((n_uniq, 4, 16), dtype=np.uint8)
                        uniq_sc = np.empty((n_uniq, 4), dtype=np.float16)
                        bounds = np.linspace(0, n_uniq, n_workers + 1, dtype=np.int64)
                        slices = [
                            (int(bounds[w]), int(bounds[w + 1]))
                            for w in range(n_workers)
                            if bounds[w] < bounds[w + 1]
                        ]

                        def _copy_chunk(rng_pair: Tuple[int, int]) -> None:
                            s0, s1 = rng_pair
                            idx_sub = uniq_rows[s0:s1]
                            uniq_qp[s0:s1] = qp_mm[idx_sub]
                            uniq_sc[s0:s1] = sc_mm[idx_sub]

                        list(pool.map(_copy_chunk, slices))
                    else:
                        uniq_qp = np.ascontiguousarray(qp_mm[uniq_rows])
                        uniq_sc = np.ascontiguousarray(sc_mm[uniq_rows])
                    p_sel = np.ascontiguousarray(uniq_qp[inv])  # (N, 4, 16) uint8
                    s_sel = np.ascontiguousarray(uniq_sc[inv])  # (N, 4) fp16
                    self._record_mmap_pages_precomputed(unique_pages)
                    return p_sel, s_sel

                p_sel = np.ascontiguousarray(qp_mm[flat_idx])  # (N, 4, 16) uint8
                s_sel = np.ascontiguousarray(sc_mm[flat_idx])  # (N, 4) fp16
                self._record_mmap_pages(flat_idx)
                return p_sel, s_sel
            finally:
                with self._lock:
                    self._active_io -= 1
                    if self._active_io == 0:
                        self._io_cv.notify_all()
        if self.mode == "ssd_stream":
            return self._read_ssd_rows(flat_idx)
        raise RuntimeError(f"lookup_rows is only supported for cpu_mmap/ssd_stream, not {self.mode!r}")

    def gather_np(self, indices_np: np.ndarray) -> np.ndarray:
        """Pure-CPU/IO gather + Q4_0 dequant `(B, T, 16)` int64 -> `(B, T, 2048)` float32 NumPy."""
        orig_shape = indices_np.shape  # (B, T, 16)
        flat_idx = indices_np.reshape(-1)
        p_sel, s_sel = self.lookup_rows(flat_idx)
        # Fast vectorized CPU dequant (for T=1, N=16 rows = 1,152 bytes -> ~5 us!)
        lo = (p_sel & 0x0F).astype(np.int16) - 8
        hi = (p_sel >> 4).astype(np.int16) - 8
        q_int = np.stack((lo, hi), axis=-1).reshape(-1, 4, 32)
        y_f32 = q_int.astype(np.float32) * s_sel.astype(np.float32)[..., None]
        return np.ascontiguousarray(y_f32.reshape(*orig_shape[:-1], orig_shape[-1] * 128))

    def _gather_bf16_u16_np(self, indices_np: np.ndarray) -> np.ndarray:
        """Pure-CPU/IO gather + Q4_0 dequant + RNE BF16 uint16 pack (halves CPU->GPU upload bytes)."""
        return _f32_to_bf16_u16_rne(self.gather_np(indices_np))

    def gather(self, indices_np: np.ndarray) -> mx.array:
        """Gather `(B, T, 16)` int64 row indices -> `(B, T, 2048)` BF16."""
        orig_shape = indices_np.shape  # (B, T, 16)
        if self.mode == "metal_nocopy":
            assert self.q_packed_mx is not None and self.scales_mx is not None
            flat_idx = indices_np.reshape(-1)
            idx_mx = mx.array(flat_idx.astype(np.uint32))
            y = q4_0_engram_gather_mlx(self.q_packed_mx, self.scales_mx, idx_mx, out_dtype=mx.bfloat16)
            return y.reshape(*orig_shape[:-1], orig_shape[-1] * 128)
        y_f32 = self.gather_np(indices_np)
        # CPU RNE BF16 pack is 2.3x-5.8x faster for decode/verify (<= 32 tokens), while GPU cast wins at prefill.
        if y_f32.size <= 65536:
            return mx.array(_f32_to_bf16_u16_rne(y_f32)).view(mx.bfloat16)
        return mx.array(y_f32).astype(mx.bfloat16)


class Qwen4PLELayer(nn.Module):
    """Layer-2 Per-Layer Embedding (PLE) with Q4_0 Engram & dilated short conv1d."""

    def __init__(self, config: CoastlineQwen4Config, engram_table: Optional[Qwen4Q4_0EngramTable] = None) -> None:
        super().__init__()
        self.hidden_size = int(config.hidden_size)
        self.hc_count = int(config.hc_count)
        self.hc_hidden_size = self.hidden_size * self.hc_count
        self.ngram_size = int(config.ngram_size)
        self.context_len = self.ngram_size - 1  # 2
        self.heads_per_ngram = int(config.heads_per_ngram)
        self.eos_id = config.eos_id_int
        self.conv_kernel_size = int(config.ple_conv_kernel_size)  # 4
        self.conv_dilation = self.ngram_size  # 3
        self.short_conv_state_len = (self.conv_kernel_size - 1) * self.conv_dilation  # 9

        self.engram_table = engram_table
        self.layer_multipliers_np: Optional[np.ndarray] = None
        self.vocab_sizes_np: Optional[np.ndarray] = None
        self.offsets_np: Optional[np.ndarray] = None
        self.layer_multipliers_mx: Optional[mx.array] = None
        self.vocab_sizes_mx: Optional[mx.array] = None
        self.offsets_mx: Optional[mx.array] = None

        self.key_proj: Optional[Qwen4QuantLinear] = None
        self.value_proj: Optional[Qwen4QuantLinear] = None
        self.norm_key = Qwen4ZeroCenteredRMSNorm(self.hc_hidden_size, group_size=self.hidden_size, eps=config.rms_norm_eps)
        self.norm_query = Qwen4ZeroCenteredRMSNorm(self.hc_hidden_size, group_size=self.hidden_size, eps=config.rms_norm_eps)
        self.norm_conv = Qwen4ZeroCenteredRMSNorm(self.hc_hidden_size, group_size=self.hidden_size, eps=config.rms_norm_eps)
        # Depthwise conv1d weight: (8192, 4) BF16
        self.conv_weight_2d = mx.zeros((self.hc_hidden_size, self.conv_kernel_size), dtype=mx.bfloat16)

    def compute_ngram_ids(
        self,
        input_ids_np: np.ndarray,
        ple_cache: Optional[Dict[str, Any]],
        *,
        snap_out: Optional[Dict[str, Any]] = None,
    ) -> np.ndarray:
        """Compute `(B, T, 16)` Engram row indices purely from `input_ids` + 2-token history."""
        B, _T = input_ids_np.shape
        ids = input_ids_np.astype(np.int64)
        if ple_cache is not None and ple_cache.get("ngram_ctx_gpu_dirty") and ple_cache.get("ngram_ctx_mx") is not None:
            ple_cache["ngram_ctx"] = np.asarray(ple_cache["ngram_ctx_mx"], dtype=np.int64).reshape(B, self.context_len).copy()
            ple_cache["ngram_ctx_gpu_dirty"] = False
        prev_ctx = (
            ple_cache["ngram_ctx"]
            if (ple_cache is not None and ple_cache.get("ngram_ctx") is not None)
            else None
        )
        assert self.layer_multipliers_np is not None and self.vocab_sizes_np is not None and self.offsets_np is not None
        if self.engram_table is not None and not self.engram_table.has_ngram_spec():
            self.engram_table.bind_ple_layer(self)

        indices, history = compute_engram_indices(
            ids,
            prev_ctx,
            layer_multipliers_np=self.layer_multipliers_np,
            vocab_sizes_np=self.vocab_sizes_np,
            offsets_np=self.offsets_np,
            ngram_size=self.ngram_size,
            heads_per_ngram=self.heads_per_ngram,
            eos_id=self.eos_id,
        )
        if snap_out is not None:
            snap_out["ngram_history"] = history
        if ple_cache is not None:
            ple_cache["ngram_ctx"] = history[:, -self.context_len:].copy()
            ple_cache["ngram_ctx_mx"] = mx.array(ple_cache["ngram_ctx"], dtype=mx.int64)
            ple_cache["ngram_ctx_gpu_dirty"] = False
        return indices

    def compute_ngram_ids_tree(
        self,
        input_ids_np: np.ndarray,
        parents: Sequence[int],
        ple_cache: Optional[Dict[str, Any]],
        *,
        snap_out: Optional[Dict[str, Any]] = None,
    ) -> np.ndarray:
        """Compute `(B, L, 16)` tree-aware Engram row indices walking `parents` without mutating `ple_cache`."""
        ids = np.asarray(input_ids_np, dtype=np.int64)
        if ids.ndim == 1:
            ids = ids.reshape(1, -1)
        B, L = ids.shape
        if len(parents) != L:
            raise ValueError(f"parents length ({len(parents)}) != L ({L})")
        if ple_cache is not None and ple_cache.get("ngram_ctx_gpu_dirty") and ple_cache.get("ngram_ctx_mx") is not None:
            ple_cache["ngram_ctx"] = np.asarray(ple_cache["ngram_ctx_mx"], dtype=np.int64).reshape(B, self.context_len).copy()
            ple_cache["ngram_ctx_gpu_dirty"] = False
        if ple_cache is not None and ple_cache.get("ngram_ctx") is not None:
            prev_ctx = np.asarray(ple_cache["ngram_ctx"], dtype=np.int64)
            if prev_ctx.ndim == 1:
                prev_ctx = prev_ctx.reshape(1, -1)
            if prev_ctx.shape != (B, self.context_len):
                prev_ctx = np.broadcast_to(prev_ctx.reshape(1, self.context_len), (B, self.context_len)).copy()
            else:
                prev_ctx = prev_ctx.copy()
        else:
            prev_ctx = np.full((B, self.context_len), int(self.eos_id), dtype=np.int64)

        assert self.layer_multipliers_np is not None and self.vocab_sizes_np is not None and self.offsets_np is not None
        if self.engram_table is not None and not self.engram_table.has_ngram_spec():
            self.engram_table.bind_ple_layer(self)

        # Gather exact shifted ancestor tokens `[s0, s1, ..., s_{ngram_size-1}]` per node
        # matching `_shift_right_ignore_eos_np` along the ancestor chain `[prev_ctx..., root, ..., node]`.
        ng_sz = int(self.ngram_size)
        eos = int(self.eos_id)
        shifted = [np.empty((B, L), dtype=np.int64) for _ in range(ng_sz)]
        p_list = [int(p) for p in parents]
        for b in range(B):
            for t in range(L):
                shifted[0][b, t] = int(ids[b, t])
                cur = p_list[t]
                ctx_idx = self.context_len - 1
                seen_eos = False
                for step in range(1, ng_sz):
                    if cur >= 0:
                        tok = int(ids[b, cur])
                        cur = p_list[cur]
                    else:
                        tok = int(prev_ctx[b, ctx_idx]) if ctx_idx >= 0 else eos
                        ctx_idx -= 1
                    if tok == eos:
                        seen_eos = True
                    shifted[step][b, t] = eos if seen_eos else tok

        m = self.layer_multipliers_np
        blocks = []
        for ng in range(2, ng_sz + 1):
            s0 = (ng - 2) * int(self.heads_per_ngram)
            s1 = s0 + int(self.heads_per_ngram)
            mixed = shifted[0] * m[0]
            for pos in range(1, ng):
                mixed = np.bitwise_xor(mixed, shifted[pos] * m[pos])
            vs = self.vocab_sizes_np[s0:s1].reshape(1, 1, -1)
            off = self.offsets_np[s0:s1].reshape(1, 1, -1)
            blocks.append(np.mod(mixed[..., None], vs) + off)
        indices = np.concatenate(blocks, axis=-1)

        if snap_out is not None:
            snap_out["is_tree"] = True
            snap_out["tree_prev_ctx"] = prev_ctx.copy()
            snap_out["tree_tokens"] = ids.copy()
        return indices

    def compute_ngram_ids_gpu_t1(self, cur_tok_mx: mx.array, ple_cache: Optional[Dict[str, Any]]) -> mx.array:
        """Zero-sync pure-GPU T=1 n-gram index computation for pipelined `metal_nocopy` decode!"""
        t0 = cur_tok_mx.reshape(1).astype(mx.int64)
        eos = mx.array([self.eos_id], dtype=mx.int64)
        if ple_cache is not None and ple_cache.get("ngram_ctx_mx") is not None:
            ctx = ple_cache["ngram_ctx_mx"].reshape(2)  # [t_{-2}, t_{-1}]
            t_m2, t_m1 = ctx[0:1], ctx[1:2]
        else:
            t_m2, t_m1 = eos, eos
        if ple_cache is not None:
            ple_cache["ngram_ctx_mx"] = mx.concatenate([t_m1, t0], axis=0)[None, :]
            ple_cache["ngram_ctx_gpu_dirty"] = True

        # Exact _shift_right_ignore_eos for [t_m2, t_m1, t0] at position 2:
        # s0 = t0; s1 = eos if (t_m1 == eos) else t_m1; s2 = eos if (t_m1 == eos or t_m2 == eos) else t_m2
        m1_is_eos = (t_m1 == eos)
        m2_is_eos = (t_m2 == eos) | m1_is_eos
        s0 = t0
        s1 = mx.where(m1_is_eos, eos, t_m1)
        s2 = mx.where(m2_is_eos, eos, t_m2)

        assert self.layer_multipliers_mx is not None and self.vocab_sizes_mx is not None and self.offsets_mx is not None
        m = self.layer_multipliers_mx
        p0 = s0 * m[0]
        p1 = s1 * m[1]
        p2 = s2 * m[2]
        mix2 = mx.bitwise_xor(p0, p1)
        mix3 = mx.bitwise_xor(mix2, p2)
        # Non-negative modulo matching Python/PyTorch remainder on int64
        vs2 = self.vocab_sizes_mx[:8]
        off2 = self.offsets_mx[:8]
        vs3 = self.vocab_sizes_mx[8:16]
        off3 = self.offsets_mx[8:16]
        r2 = mx.remainder(mix2, vs2)
        r2 = mx.where(r2 < 0, r2 + vs2, r2) + off2
        r3 = mx.remainder(mix3, vs3)
        r3 = mx.where(r3 < 0, r3 + vs3, r3) + off3
        return mx.concatenate([r2, r3], axis=0).astype(mx.uint32)

    def _short_conv(
        self,
        x: mx.array,
        ple_cache: Optional[Dict[str, Any]],
        *,
        snap_out: Optional[Dict[str, Any]] = None,
    ) -> mx.array:
        """Dilated depthwise causal conv1d (`k=4, d=3, state_len=9`) + SiLU."""
        B, T, C = x.shape
        if ple_cache is not None and ple_cache.get("conv_state") is not None:
            state = ple_cache["conv_state"]
        else:
            state = mx.zeros((B, self.short_conv_state_len, C), dtype=x.dtype)

        full = mx.concatenate([state, x], axis=1)  # (B, 9 + T, C)
        if snap_out is not None:
            snap_out["conv_history"] = full
        if ple_cache is not None:
            ple_cache["conv_state"] = mx.contiguous(full[:, -self.short_conv_state_len:, :])

        # Exact dilated conv: sum_{j=0..3} full[:, t + j*3, :] * w[:, j]
        w = self.conv_weight_2d.astype(x.dtype)  # (C, 4)
        if T == 1:
            acc = (
                full[:, 0, :] * w[:, 0]
                + full[:, 3, :] * w[:, 1]
                + full[:, 6, :] * w[:, 2]
                + full[:, 9, :] * w[:, 3]
            )
            return nn.silu(acc.astype(mx.float32)).astype(x.dtype)[:, None, :]

        acc = (
            full[:, 0:T, :] * w[:, 0]
            + full[:, 3 : 3 + T, :] * w[:, 1]
            + full[:, 6 : 6 + T, :] * w[:, 2]
            + full[:, 9 : 9 + T, :] * w[:, 3]
        )
        return nn.silu(acc.astype(mx.float32)).astype(x.dtype)

    def __call__(
        self,
        hidden_states: mx.array,
        embeddings: mx.array,
        ple_cache: Optional[Dict[str, Any]] = None,
        *,
        snap_out: Optional[Dict[str, Any]] = None,
        hidden_in: Optional[mx.array] = None,
        tree_plan: Optional[Any] = None,
    ) -> mx.array:
        B, T, _ = hidden_states.shape
        assert self.key_proj is not None and self.value_proj is not None
        is_tree = bool(tree_plan is not None and getattr(tree_plan, "is_tree", False))

        # Share input Basis_2048 FWHT ONCE across key_proj and value_proj when both share basis_right!
        if (
            isinstance(self.key_proj, Qwen4QuantLinear)
            and isinstance(self.value_proj, Qwen4QuantLinear)
            and self.key_proj.basis_right is self.value_proj.basis_right
            and self.key_proj.basis_right is not None
        ):
            prefill_rot_dtype = (
                mx.float16
                if (qwen4_fp16_prefill_enabled() or qwen4_fused_prefill_mma_enabled())
                else mx.bfloat16
            )
            emb_rot = self.key_proj.basis_right.apply_last(
                embeddings, out_dtype=mx.float32 if B * T <= 8 else prefill_rot_dtype
            )
            key_raw = self.key_proj(emb_rot, apply_right=False, apply_left=True, out_dtype=hidden_states.dtype)
            value = self.value_proj(emb_rot, apply_right=False, apply_left=True, out_dtype=hidden_states.dtype)
        else:
            key_raw = self.key_proj(embeddings)
            value = self.value_proj(embeddings)

        if is_tree:
            prev_state = ple_cache.get("conv_state") if ple_cache is not None else None
            if ple_mix_metal_enabled() and can_use_ple_mix_all_t(
                key_raw,
                hidden_states,
                value,
                self.norm_key.weight_plus_1,
                self.norm_query.weight_plus_1,
                self.norm_conv.weight_plus_1,
            ):
                gated, normed = fused_ple_mix_all_t(
                    key_raw,
                    hidden_states,
                    value,
                    self.norm_key.weight_plus_1,
                    self.norm_query.weight_plus_1,
                    self.norm_conv.weight_plus_1,
                    eps=self.norm_key.eps,
                )
            else:
                key_normed = self.norm_key(key_raw).reshape(B, T, self.hc_count, self.hidden_size)
                query_normed = self.norm_query(hidden_states).reshape(B, T, self.hc_count, self.hidden_size)
                gate = (
                    mx.sum(
                        key_normed.astype(mx.float32) * query_normed.astype(mx.float32),
                        axis=-1,
                        keepdims=True,
                    )
                    / math.sqrt(float(self.hidden_size))
                )
                gate = mx.sqrt(mx.maximum(mx.abs(gate), 1e-6)) * mx.sign(gate)
                gated = (
                    (mx.sigmoid(gate) * value.astype(mx.float32)[:, :, None, :])
                    .astype(hidden_states.dtype)
                    .reshape(B, T, self.hc_hidden_size)
                )
                normed = self.norm_conv(gated)
            out_h = fused_ple_conv_tree(
                gated,
                normed,
                prev_state,
                self.conv_weight_2d,
                tree_plan.parents,
                hidden_in=hidden_in,
            )
            if snap_out is not None:
                snap_out["is_tree"] = True
                snap_out["tree_prev_conv"] = prev_state
                snap_out["tree_gated_normed"] = normed
            return out_h

        if (
            B == 1
            and T == 1
            and snap_out is None
            and getattr(self, "use_fused_ple", False)
            and self.conv_weight_2d is not None
        ):
            state = (
                ple_cache["conv_state"]
                if (ple_cache is not None and ple_cache.get("conv_state") is not None)
                else mx.zeros((1, self.short_conv_state_len, self.hc_hidden_size), dtype=hidden_states.dtype)
            )
            eps_mx = getattr(self, "_eps_mx", None)
            if eps_mx is None:
                eps_mx = mx.array([self.norm_key.eps], dtype=mx.float32)
                self._eps_mx = eps_mx
            out_h, new_state = fused_ple_gate_conv_t1(
                hidden_states, key_raw, value,
                self.norm_key.weight_plus_1, self.norm_query.weight_plus_1, self.norm_conv.weight_plus_1,
                state, self.conv_weight_2d, eps_mx,
            )
            if ple_cache is not None:
                ple_cache["conv_state"] = new_state
            return (hidden_in + out_h) if hidden_in is not None else out_h

        if (
            ple_all_t_enabled()
            and self.conv_weight_2d is not None
            and can_use_ple_conv_all_t(
                key_raw,
                key_raw,
                ple_cache.get("conv_state") if ple_cache is not None else None,
                self.conv_weight_2d,
                hidden_in=hidden_in,
            )
        ):
            prev_state = ple_cache.get("conv_state") if ple_cache is not None else None
            if ple_mix_metal_enabled() and can_use_ple_mix_all_t(
                key_raw,
                hidden_states,
                value,
                self.norm_key.weight_plus_1,
                self.norm_query.weight_plus_1,
                self.norm_conv.weight_plus_1,
            ):
                gated, normed = fused_ple_mix_all_t(
                    key_raw,
                    hidden_states,
                    value,
                    self.norm_key.weight_plus_1,
                    self.norm_query.weight_plus_1,
                    self.norm_conv.weight_plus_1,
                    eps=self.norm_key.eps,
                )
            else:
                key_normed = self.norm_key(key_raw).reshape(B, T, self.hc_count, self.hidden_size)
                query_normed = self.norm_query(hidden_states).reshape(B, T, self.hc_count, self.hidden_size)
                gate = (
                    mx.sum(
                        key_normed.astype(mx.float32) * query_normed.astype(mx.float32),
                        axis=-1,
                        keepdims=True,
                    )
                    / math.sqrt(float(self.hidden_size))
                )
                gate = mx.sqrt(mx.maximum(mx.abs(gate), 1e-6)) * mx.sign(gate)
                gated = (
                    (mx.sigmoid(gate) * value.astype(mx.float32)[:, :, None, :])
                    .astype(hidden_states.dtype)
                    .reshape(B, T, self.hc_hidden_size)
                )
                normed = self.norm_conv(gated)
            if snap_out is not None:
                out_h, new_state, conv_hist = fused_ple_conv_all_t(
                    gated,
                    normed,
                    prev_state,
                    self.conv_weight_2d,
                    hidden_in=hidden_in,
                    return_conv_history=True,
                )
                snap_out["conv_history"] = conv_hist
            else:
                out_h, new_state = fused_ple_conv_all_t(
                    gated,
                    normed,
                    prev_state,
                    self.conv_weight_2d,
                    hidden_in=hidden_in,
                    return_conv_history=False,
                )
            if ple_cache is not None:
                ple_cache["conv_state"] = new_state
            return out_h

        key_normed = self.norm_key(key_raw).reshape(B, T, self.hc_count, self.hidden_size)
        query_normed = self.norm_query(hidden_states).reshape(B, T, self.hc_count, self.hidden_size)

        gate = mx.sum(key_normed.astype(mx.float32) * query_normed.astype(mx.float32), axis=-1, keepdims=True) / math.sqrt(float(self.hidden_size))
        gate = mx.sqrt(mx.maximum(mx.abs(gate), 1e-6)) * mx.sign(gate)
        gated_value = (mx.sigmoid(gate) * value.astype(mx.float32)[:, :, None, :]).astype(hidden_states.dtype)
        gated_flat = gated_value.reshape(B, T, self.hc_hidden_size)
        gated_normed = self.norm_conv(gated_flat)
        out_h = gated_flat + self._short_conv(gated_normed, ple_cache, snap_out=snap_out)
        return (hidden_in + out_h) if hidden_in is not None else out_h


# ==============================================================================
# 5. GatedDeltaNet (30 Layers) & Qwen Sparse Attention (10 Layers)
# ==============================================================================


class Qwen4GatedDeltaNet(nn.Module):
    """Qwen4 GatedDeltaNet (`30` layers, BF16 `in_proj_a`/`b`, `sigmoid` gated RMSNorm)."""

    def __init__(self, config: CoastlineQwen4Config) -> None:
        super().__init__()
        self.hidden_size = int(config.hidden_size)
        self.num_k_heads = int(config.linear_num_key_heads)
        self.head_k_dim = int(config.linear_key_head_dim)
        self.num_v_heads = int(config.linear_num_value_heads)
        self.head_v_dim = int(config.linear_value_head_dim)
        self.conv_kernel_size = int(config.linear_conv_kernel_dim)
        self.key_dim = self.num_k_heads * self.head_k_dim
        self.value_dim = self.num_v_heads * self.head_v_dim
        self.conv_dim = self.key_dim * 2 + self.value_dim

        self.in_proj_qkv: Optional[Qwen4QuantLinear] = None
        self.in_proj_z: Optional[Qwen4QuantLinear] = None
        self.out_proj: Optional[Qwen4QuantLinear] = None

        # Protected BF16 decay gates (also fused [64, 2048] for 1-launch B=1 decode)
        self.in_proj_a_weight = mx.zeros((self.num_v_heads, self.hidden_size), dtype=mx.bfloat16)
        self.in_proj_b_weight = mx.zeros((self.num_v_heads, self.hidden_size), dtype=mx.bfloat16)
        self.in_proj_ab_weight: Optional[mx.array] = None
        self.basis_out_in = get_qwen4_basis(self.value_dim, BACKBONE_RIGHT_SEED)

        self.conv_weight = mx.zeros((self.conv_dim, self.conv_kernel_size, 1), dtype=mx.bfloat16)
        self._conv_weight_2d: Optional[mx.array] = None
        self.A_log = mx.zeros((self.num_v_heads,), dtype=mx.float32)
        self.dt_bias = mx.ones((self.num_v_heads,), dtype=mx.float32)
        self.norm = Qwen4RMSNormGated(self.head_v_dim, eps=config.rms_norm_eps, activation=config.output_gate_type)
        self.basis_in = get_qwen4_basis(self.hidden_size, BACKBONE_RIGHT_SEED)
        self.use_gdn_v2 = False

    def set_conv_weight(self, w: mx.array) -> None:
        if w.shape[-1] != 1 and w.shape[1] == 1:
            w = mx.moveaxis(w, 2, 1)
        self.conv_weight = mx.contiguous(w.astype(mx.bfloat16))
        self._conv_weight_2d = mx.contiguous(self.conv_weight[:, :, 0])
        mx.eval(self.conv_weight, self._conv_weight_2d)

    def __call__(
        self,
        hidden_states: mx.array,
        cache: Optional[ArraysCache] = None,
        use_fused: bool = True,
        return_rot: bool = False,
        x_rot_in: Optional[mx.array] = None,
        *,
        capture_snapshots: bool = False,
        snap_out: Optional[Dict[str, Any]] = None,
        tree_plan: Optional[Any] = None,
    ) -> mx.array:
        B, L, _ = hidden_states.shape
        assert self.in_proj_qkv is not None and self.in_proj_z is not None and self.out_proj is not None
        is_tree = bool(tree_plan is not None and getattr(tree_plan, "is_tree", False))

        # Share input Basis_2048 once across in_proj_qkv and in_proj_z!
        prefill_rot_dtype = (
            mx.float16
            if (qwen4_fp16_prefill_enabled() or qwen4_fused_prefill_mma_enabled())
            else mx.bfloat16
        )
        x_rot = x_rot_in if x_rot_in is not None else self.basis_in.apply_last(
            hidden_states, out_dtype=mx.float32 if B * L <= 8 else prefill_rot_dtype
        )
        mixed_qkv = self.in_proj_qkv(x_rot, apply_right=False, apply_left=True, out_dtype=hidden_states.dtype)
        z = self.in_proj_z(x_rot, apply_right=False, apply_left=True, out_dtype=hidden_states.dtype).reshape(
            B, L, self.num_v_heads, self.head_v_dim
        )
        if (
            self.use_gdn_v2
            and use_fused
            and not capture_snapshots
            and not is_tree
            and B == 1
            and L == 1
            and self._conv_weight_2d is not None
            and self.in_proj_ab_weight is not None
            and hidden_states.dtype == mx.bfloat16
            and self.hidden_size == 2048
            and self.num_k_heads == 16
            and self.head_k_dim == 128
            and self.num_v_heads == 32
            and self.head_v_dim == 128
            and self.conv_kernel_size == 4
        ):
            n_keep = self.conv_kernel_size - 1
            if cache is not None and cache[0] is not None:
                conv_state = cache[0]
            else:
                conv_state, _ = get_shared_cold_zero_gdn_states(
                    1, self.conv_dim, n_keep, self.num_v_heads, self.head_v_dim, self.head_k_dim,
                    conv_dtype=mx.bfloat16, state_dtype=mx.float32,
                )
            g, beta = fused_gdn_ab_gates_t1(hidden_states, self.in_proj_ab_weight, self.A_log, self.dt_bias)
            q_in, k_in, v, new_conv_state = fused_gdn_pre_delta_noab_t1(mixed_qkv, conv_state, self._conv_weight_2d)
            if cache is not None:
                cache[0] = new_conv_state
            out, new_state, _, _ = qwen4_gdn_step_or_deferred(
                q_in, k_in, v, g, beta, cache, t1_f4_fn=fused_gated_delta_t1_f4
            )
            if cache is not None:
                set_qwen4_gdn_ssm_state(cache, new_state, clear_pending=True)
            out_rot = fused_gdn_norm_sigmoid_rht4096(
                out, z, self.norm.weight, self.basis_out_in.signs, eps=self.norm.eps
            )
            if return_rot:
                return self.out_proj(out_rot, apply_right=False, apply_left=False)
            return self.out_proj(out_rot, apply_right=False, apply_left=True, out_dtype=hidden_states.dtype)

        if self.in_proj_ab_weight is not None and B * L <= 8:
            ab = mx.matmul(hidden_states, self.in_proj_ab_weight.T)
            a, b = ab[..., : self.num_v_heads], ab[..., self.num_v_heads :]
        elif B * L > 8 and qwen4_fp16_prefill_enabled():
            h_f16 = _safe_fp16_cast(hidden_states)
            if self.in_proj_ab_weight is not None:
                ab = mx.matmul(h_f16, self.in_proj_ab_weight.astype(mx.float16).T).astype(hidden_states.dtype)
                a, b = ab[..., : self.num_v_heads], ab[..., self.num_v_heads :]
            else:
                a = mx.matmul(h_f16, self.in_proj_a_weight.astype(mx.float16).T).astype(hidden_states.dtype)
                b = mx.matmul(h_f16, self.in_proj_b_weight.astype(mx.float16).T).astype(hidden_states.dtype)
        else:
            a = mx.matmul(hidden_states, self.in_proj_a_weight.T)
            b = mx.matmul(hidden_states, self.in_proj_b_weight.T)

        n_keep = self.conv_kernel_size - 1
        zero_conv_shared, zero_ssm_shared = get_shared_cold_zero_gdn_states(
            B, self.conv_dim, n_keep, self.num_v_heads, self.head_v_dim, self.head_k_dim,
            conv_dtype=mixed_qkv.dtype, state_dtype=mx.float32,
        )
        conv_state = cache[0] if (cache is not None and cache[0] is not None) else zero_conv_shared
        state = cache[1] if cache is not None else None
        want_snap = bool(capture_snapshots and cache is not None and snap_out is not None)

        if (
            use_fused
            and not is_tree
            and B == 1
            and 2 <= L <= 8
            and self._conv_weight_2d is not None
            and self.num_k_heads == 16
            and self.num_v_heads == 32
            and self.head_k_dim == 128
            and self.head_v_dim == 128
            and self.conv_kernel_size == 4
            and gdn_packed_window_verify_enabled()
        ):
            if cache is not None:
                flush_qwen4_gdn_layer(cache)
            base_ssm = cache[1] if (cache is not None and cache[1] is not None) else zero_ssm_shared
            y_normed, new_conv_state, new_state, k_in, v_in, g, beta = fused_gdn_packed_window_verify(
                mixed_qkv,
                z,
                conv_state,
                self._conv_weight_2d,
                a,
                b,
                self.A_log,
                self.dt_bias,
                self.norm.weight,
                state_in=base_ssm,
                eps=self.norm.eps,
            )
            if cache is not None:
                cache[0] = new_conv_state
                set_qwen4_gdn_ssm_state(cache, new_state, clear_pending=True)
            if want_snap:
                snap_out["conv_history"] = mx.concatenate([conv_state, mixed_qkv], axis=1)
                snap_out["pre_ssm"] = base_ssm
                snap_out["pending_prefix"] = None
                snap_out["replay_args"] = (k_in, v_in, g, beta)
                snap_out["ssm_snaps"] = None
            return self.out_proj(y_normed, apply_right=True, apply_left=not return_rot, out_dtype=hidden_states.dtype)

        if is_tree:
            if (
                use_fused
                and B == 1
                and 1 <= L <= 16
                and self._conv_weight_2d is not None
                and self.head_k_dim == 128
                and self.head_v_dim == 128
                and self.conv_kernel_size == 4
            ):
                q_in, k_in, v, g, beta = fused_gdn_prefill_prework_slide4_tree(
                    mixed_qkv,
                    conv_state,
                    self._conv_weight_2d,
                    a,
                    b,
                    self.A_log,
                    self.dt_bias,
                    tree_plan.parents,
                    num_k_heads=self.num_k_heads,
                    num_v_heads=self.num_v_heads,
                    head_k_dim=self.head_k_dim,
                    head_v_dim=self.head_v_dim,
                    fp32_silu=True,
                )
            else:
                # Exact tree-walk conv1d + SiLU + L2-norm fallback for arbitrary test dimensions.
                p_list = [int(p) for p in tree_plan.parents]
                w2d = (
                    self._conv_weight_2d
                    if self._conv_weight_2d is not None
                    else self.conv_weight[:, :, 0]
                ).astype(mx.float32)  # (C, k)
                conv_rows = []
                for t_idx in range(L):
                    taps: List[mx.array] = [mixed_qkv[:, t_idx, :]]
                    cur = p_list[t_idx]
                    hist_off = n_keep - 1
                    for _step in range(1, self.conv_kernel_size):
                        if cur >= 0:
                            taps.append(mixed_qkv[:, cur, :])
                            cur = p_list[cur]
                        else:
                            taps.append(conv_state[:, max(hist_off, 0), :])
                            hist_off -= 1
                    taps.reverse()  # oldest -> newest matching conv_w[:, 0..k-1]
                    acc = mx.zeros((B, self.conv_dim), dtype=mx.float32)
                    for j_tap, tap_val in enumerate(taps):
                        acc = acc + tap_val.astype(mx.float32) * w2d[:, j_tap]
                    conv_rows.append(nn.silu(acc).astype(mixed_qkv.dtype)[:, None, :])
                conv_out = mx.concatenate(conv_rows, axis=1)
                q_flat, k_flat, v_flat = mx.split(conv_out, [self.key_dim, 2 * self.key_dim], axis=-1)
                q = q_flat.reshape(B, L, self.num_k_heads, self.head_k_dim)
                k = k_flat.reshape(B, L, self.num_k_heads, self.head_k_dim)
                v = v_flat.reshape(B, L, self.num_v_heads, self.head_v_dim)
                q_f = q.astype(mx.float32)
                q_in = (
                    (q_f * mx.rsqrt(mx.sum(q_f * q_f, axis=-1, keepdims=True) + 1e-6))
                    * (self.head_k_dim ** -0.5)
                ).astype(v.dtype)
                k_f = k.astype(mx.float32)
                k_in = (k_f * mx.rsqrt(mx.sum(k_f * k_f, axis=-1, keepdims=True) + 1e-6)).astype(v.dtype)
                g = mx.exp(-mx.exp(self.A_log) * nn.softplus(a.astype(mx.float32) + self.dt_bias))
                beta = mx.sigmoid(b.astype(mx.float32))
            # Never clobber cache[0] or cache[1] during tree verification!
            out, new_state, base_ssm, pending = qwen4_gdn_step_or_deferred(
                q_in, k_in, v, g, beta, cache, write_state=False, tree_meta=tree_plan
            )
            if want_snap:
                snap_out["is_tree"] = True
                snap_out["conv_history"] = None
                snap_out["conv_pair"] = (conv_state, mixed_qkv)
                snap_out["pre_ssm"] = base_ssm
                snap_out["pending_prefix"] = pending
                snap_out["replay_args"] = (q_in, k_in, v, g, beta)
                snap_out["ssm_snaps"] = None
                snap_out["state_written"] = new_state is not None
        elif use_fused and L == 1 and self._conv_weight_2d is not None:
            q_in, k_in, v, g, beta, new_conv_state = fused_gdn_pre_delta_decode(
                mixed_qkv, a, b, conv_state, self._conv_weight_2d, self.A_log, self.dt_bias,
                key_dim=self.key_dim, value_dim=self.value_dim,
                num_k_heads=self.num_k_heads, head_k_dim=self.head_k_dim,
                num_v_heads=self.num_v_heads, head_v_dim=self.head_v_dim,
            )
            if want_snap:
                snap_out["conv_history"] = mx.concatenate([conv_state, mixed_qkv], axis=1)
            if cache is not None:
                cache[0] = new_conv_state
            out, new_state, base_ssm, pending = qwen4_gdn_step_or_deferred(q_in, k_in, v, g, beta, cache)
            if want_snap:
                snap_out["pre_ssm"] = base_ssm
                snap_out["pending_prefix"] = pending
                snap_out["ssm_snaps"] = None
        elif (
            use_fused
            and 2 <= L <= 16
            and self._conv_weight_2d is not None
            and self.head_k_dim == 128
            and self.head_v_dim == 128
            and self.conv_kernel_size == 4
            and gdn_prefill_prework_enabled()
        ):
            q_in, k_in, v, g, beta, new_conv_state = fused_gdn_prefill_prework_slide4(
                mixed_qkv,
                conv_state,
                self._conv_weight_2d,
                a,
                b,
                self.A_log,
                self.dt_bias,
                num_k_heads=self.num_k_heads,
                num_v_heads=self.num_v_heads,
                head_k_dim=self.head_k_dim,
                head_v_dim=self.head_v_dim,
                fp32_silu=True,
                write_conv_state=True,
            )
            if cache is not None:
                cache[0] = new_conv_state
            skip_state_write = bool(want_snap and gdn_verify_no_state_write_enabled())
            out, new_state, base_ssm, pending = qwen4_gdn_step_or_deferred(
                q_in, k_in, v, g, beta, cache, write_state=not skip_state_write
            )
            if want_snap:
                # Zero-copy deferred GDN rollback: defer conv_history slice until rollback(keep < verify_len).
                snap_out["conv_history"] = None
                snap_out["conv_pair"] = (conv_state, mixed_qkv)
                snap_out["pre_ssm"] = base_ssm
                snap_out["pending_prefix"] = pending
                snap_out["replay_args"] = (q_in, k_in, v, g, beta)
                snap_out["ssm_snaps"] = None
                snap_out["state_written"] = new_state is not None
        elif use_fused and 2 <= L <= 8 and self._conv_weight_2d is not None:
            q_in, k_in, v, g, beta, conv_input = fused_gdn_pre_delta_multi(
                mixed_qkv, a, b, conv_state, self._conv_weight_2d, self.A_log, self.dt_bias,
                key_dim=self.key_dim, value_dim=self.value_dim,
                num_k_heads=self.num_k_heads, head_k_dim=self.head_k_dim,
                num_v_heads=self.num_v_heads, head_v_dim=self.head_v_dim,
            )
            if cache is not None:
                cache[0] = mx.contiguous(conv_input[:, -n_keep:, :])
            skip_state_write = bool(want_snap and gdn_verify_no_state_write_enabled())
            out, new_state, base_ssm, pending = qwen4_gdn_step_or_deferred(
                q_in, k_in, v, g, beta, cache, write_state=not skip_state_write
            )
            if want_snap:
                # Zero-copy deferred GDN rollback: keep untouched `base_ssm` + tiny replay tuple (~15 KB).
                snap_out["conv_history"] = conv_input
                snap_out["pre_ssm"] = base_ssm
                snap_out["pending_prefix"] = pending
                snap_out["replay_args"] = (q_in, k_in, v, g, beta)
                snap_out["ssm_snaps"] = None
                snap_out["state_written"] = new_state is not None
        else:
            conv_input: Optional[mx.array] = None
            if (
                use_fused
                and L > 8
                and self._conv_weight_2d is not None
                and self.head_k_dim == 128
                and self.head_v_dim == 128
                and self.conv_kernel_size == 4
                and gdn_prefill_prework_enabled()
            ):
                q_in, k_in, v, g, beta, new_conv_state = fused_gdn_prefill_prework_slide4(
                    mixed_qkv,
                    conv_state,
                    self._conv_weight_2d,
                    a,
                    b,
                    self.A_log,
                    self.dt_bias,
                    num_k_heads=self.num_k_heads,
                    num_v_heads=self.num_v_heads,
                    head_k_dim=self.head_k_dim,
                    head_v_dim=self.head_v_dim,
                )
                if cache is not None:
                    cache[0] = new_conv_state
                if want_snap:
                    conv_input = mx.concatenate([conv_state, mixed_qkv], axis=1)
            else:
                conv_input = mx.concatenate([conv_state, mixed_qkv], axis=1)
                if cache is not None:
                    cache[0] = mx.contiguous(conv_input[:, -n_keep:, :])
                conv_out = nn.silu(mx.conv1d(conv_input, self.conv_weight, groups=self.conv_dim))
                q_flat, k_flat, v_flat = mx.split(conv_out, [self.key_dim, 2 * self.key_dim], axis=-1)
                q = q_flat.reshape(B, L, self.num_k_heads, self.head_k_dim)
                k = k_flat.reshape(B, L, self.num_k_heads, self.head_k_dim)
                v = v_flat.reshape(B, L, self.num_v_heads, self.head_v_dim)

                q_f = q.astype(mx.float32)
                q_in = ((q_f * mx.rsqrt(mx.sum(q_f * q_f, axis=-1, keepdims=True) + 1e-6)) * (self.head_k_dim ** -0.5)).astype(v.dtype)
                k_f = k.astype(mx.float32)
                k_in = (k_f * mx.rsqrt(mx.sum(k_f * k_f, axis=-1, keepdims=True) + 1e-6)).astype(v.dtype)

                g = mx.exp(-mx.exp(self.A_log) * nn.softplus(a.astype(mx.float32) + self.dt_bias))
                beta = mx.sigmoid(b.astype(mx.float32))
            if L <= 8 and cache is not None:
                out, new_state, base_ssm, pending = qwen4_gdn_step_or_deferred(q_in, k_in, v, g, beta, cache)
            else:
                if cache is not None:
                    flush_qwen4_gdn_layer(cache)
                state = cache[1] if cache is not None else None
                if state is None:
                    state = zero_ssm_shared
                base_ssm, pending = state, None
                if can_use_gdn_wy_prefill(L, self.head_k_dim, self.head_v_dim, mask=None):
                    out, new_state = gated_delta_wy_prefill(q_in, k_in, v, g, beta, state=state)
                elif (
                    L > 8
                    and self.head_k_dim == 128
                    and self.head_v_dim == 128
                    and gdn_prompt_delta_xor_enabled()
                ):
                    out, new_state = fused_gdn_prompt_delta_xor(q_in, k_in, v, g, beta, state_in=state)
                else:
                    out, new_state = gated_delta_kernel(q_in, k_in, v, g, beta, state, mask=None)
            if want_snap and L >= 2:
                snap_out["conv_history"] = conv_input
                snap_out["pre_ssm"] = base_ssm
                snap_out["pending_prefix"] = pending
                snap_out["replay_args"] = (q_in, k_in, v, g, beta)
                snap_out["ssm_snaps"] = None
            elif want_snap:
                snap_out["conv_history"] = conv_input
                snap_out["pre_ssm"] = base_ssm
                snap_out["pending_prefix"] = pending
                snap_out["ssm_snaps"] = None

        if cache is not None and new_state is not None:
            set_qwen4_gdn_ssm_state(cache, new_state, clear_pending=True)

        if use_fused and B == 1 and L == 1 and self.value_dim == 4096:
            out_rot = fused_gdn_norm_sigmoid_rht4096(
                out, z, self.norm.weight, self.basis_out_in.signs, eps=self.norm.eps
            )
            if return_rot:
                return self.out_proj(out_rot, apply_right=False, apply_left=False)
            return self.out_proj(out_rot, apply_right=False, apply_left=True, out_dtype=hidden_states.dtype)

        if (
            use_fused
            and self.value_dim == 4096
            and self.num_v_heads == 32
            and self.head_v_dim == 128
            and gdn_norm_rht_multi_enabled()
        ):
            out_rot = fused_gdn_norm_sigmoid_rht4096_multi(
                out,
                z,
                self.norm.weight,
                self.basis_out_in.signs,
                eps=self.norm.eps,
                out_dtype=mx.float32 if B * L <= 8 else prefill_rot_dtype,
                match_t1_round=(B * L <= 8 and verify_fp32_parity_enabled()),
            )
            if return_rot:
                return self.out_proj(out_rot, apply_right=False, apply_left=False)
            return self.out_proj(out_rot, apply_right=False, apply_left=True, out_dtype=hidden_states.dtype)

        out = self.norm(out, z).reshape(B, L, self.value_dim)
        return self.out_proj(out, apply_right=True, apply_left=True)


def qsa_sparse_prefill_enabled() -> bool:
    """Return True when `COASTLINE_QSA_SPARSE_PREFILL=1` (opt-in; default False = exact dense masked SDPA)."""
    return resolve_g13_bool_flag("COASTLINE_QSA_SPARSE_PREFILL", default_on_g13=False)


def resolve_qsa_prefill_budget(default_budget: int, compress_ratio: int = 4) -> int:
    """Resolve `COASTLINE_QSA_PREFILL_BUDGET` (`0`/unset = `default_budget`)."""
    raw = os.environ.get("COASTLINE_QSA_PREFILL_BUDGET")
    if raw is None or raw.strip().lower() in ("", "0", "auto", "none"):
        return int(default_budget)
    try:
        val = int(raw.strip())
    except ValueError as exc:
        raise ValueError(
            f"Invalid COASTLINE_QSA_PREFILL_BUDGET={raw!r}; expected positive integer or 0/auto."
        ) from exc
    if val == 0:
        return int(default_budget)
    if val < int(compress_ratio):
        raise ValueError(
            f"Invalid COASTLINE_QSA_PREFILL_BUDGET={val}; expected >= {compress_ratio}."
        )
    return val


class Qwen4Attention(nn.Module):
    """Qwen4 QSA Full Attention (`10` layers, `16Q/2KV`, `head_dim=256`, `rotary_dim=64`, QSA indexer)."""

    def __init__(self, config: CoastlineQwen4Config) -> None:
        super().__init__()
        self.hidden_size = int(config.hidden_size)
        self.num_heads = int(config.num_attention_heads)
        self.num_kv_heads = int(config.num_key_value_heads)
        self.head_dim = int(config.head_dim)
        self.rotary_dim = int(config.rotary_dim)
        self.rope_theta = float(config.rope_theta)
        self.scale = float(self.head_dim ** -0.5)

        self.q_proj: Optional[Qwen4QuantLinear] = None
        self.k_proj: Optional[Qwen4QuantLinear] = None
        self.v_proj: Optional[Qwen4QuantLinear] = None
        self.o_proj: Optional[Qwen4QuantLinear] = None

        self.q_norm = Qwen4ZeroCenteredRMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = Qwen4ZeroCenteredRMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.basis_in = get_qwen4_basis(self.hidden_size, BACKBONE_RIGHT_SEED)
        self.basis_out_in = get_qwen4_basis(self.num_heads * self.head_dim, BACKBONE_RIGHT_SEED)

        # QSA Indexer (BF16)
        self.idx_n_heads = int(config.indexer_n_heads)
        self.idx_kv_heads = int(config.indexer_kv_heads)
        self.idx_head_dim = int(config.indexer_head_dim)
        self.idx_budget = int(config.indexer_budget)
        self.idx_compress = int(config.indexer_compress_ratio)
        self.idx_block_topk = self.idx_budget // self.idx_compress  # 512
        self.index_qk_weight = mx.zeros(((self.idx_n_heads + self.idx_kv_heads) * self.idx_head_dim, self.hidden_size), dtype=mx.bfloat16)
        self.idx_q_norm = Qwen4ZeroCenteredRMSNorm(self.idx_head_dim, eps=config.rms_norm_eps)
        self.idx_k_norm = Qwen4ZeroCenteredRMSNorm(self.idx_head_dim, eps=config.rms_norm_eps)
        self._cached_idx_w_id: int = -1
        self._cached_idx_k_w_t: Optional[mx.array] = None
        self._cached_idx_q_w_t: Optional[mx.array] = None

    def _get_index_qk_weights_t(self) -> Tuple[mx.array, mx.array]:
        """Return pre-materialized contiguous `(index_q_weight.T, index_k_weight.T)` invalidated on weight swap."""
        w_id = id(self.index_qk_weight)
        if w_id != self._cached_idx_w_id or self._cached_idx_k_w_t is None or self._cached_idx_q_w_t is None:
            k_start = self.idx_n_heads * self.idx_head_dim
            self._cached_idx_q_w_t = mx.contiguous(self.index_qk_weight[:k_start].T)
            self._cached_idx_k_w_t = mx.contiguous(self.index_qk_weight[k_start:].T)
            self._cached_idx_w_id = w_id
        return self._cached_idx_q_w_t, self._cached_idx_k_w_t

    def _update_qsa_pooled_keys_only(
        self,
        hidden_states: mx.array,
        offset: int,
        kv_len: int,
        idx_cache: Optional[Dict[str, Any]],
        *,
        budget: int,
        capture_snapshots: bool = False,
        idx_snap_out: Optional[Dict[str, Any]] = None,
    ) -> Tuple[Optional[mx.array], int]:
        """Update incremental QSA pooled-key cache and return `(pooled_k[B, n_blocks, 128], n_blocks)` if `kv_len > budget`."""
        B, L, _ = hidden_states.shape
        _, idx_k_w_t = self._get_index_qk_weights_t()
        raw_k_cur = mx.matmul(hidden_states, idx_k_w_t)  # (B, L, 128)

        flush_thresh = min(self.idx_budget, int(budget))
        if idx_cache is not None:
            n_pooled_cur = int(idx_cache.get("n_pooled", 0))
            prev_partial_cur = idx_cache.get("partial_keys")
            pending_cur = idx_cache.get("pending_chunks") or ()
            rep_len = (
                n_pooled_cur * self.idx_compress
                + (int(prev_partial_cur.shape[1]) if prev_partial_cur is not None else 0)
                + sum(int(p.shape[1]) for p in pending_cur)
            )
            if rep_len != offset:
                raise ValueError(
                    f"QSA indexer cache length ({rep_len}) does not match KV cache offset ({offset}); "
                    "resuming or trimming KV cache without a matching indexer cache is unsupported."
                )
            pending = idx_cache.get("pending_chunks")
            if pending is None:
                pending = []
                idx_cache["pending_chunks"] = pending
            pending.append(raw_k_cur)
            if kv_len > flush_thresh or L > 1 or len(pending) >= 16 or capture_snapshots:
                prev_partial = idx_cache.get("partial_keys")
                parts = ([prev_partial] if prev_partial is not None else []) + pending
                partial = parts[0] if len(parts) == 1 else mx.concatenate(parts, axis=1)
                pending.clear()
                n_pooled = int(idx_cache.get("n_pooled", 0))
                if capture_snapshots and idx_snap_out is not None:
                    idx_snap_out["prev_offset"] = int(offset)
                    idx_snap_out["base_pooled"] = int(n_pooled)
                    idx_snap_out["raw_tail"] = partial
                    idx_snap_out["compress"] = int(self.idx_compress)
                n_avail = int(partial.shape[1])
                n_new = n_avail // self.idx_compress
                rem = n_avail - n_new * self.idx_compress
                pooled_keys = idx_cache.get("pooled_keys")
                if n_new > 0:
                    if (
                        qwen4_qsa_fast_indexer_enabled()
                        and self.idx_head_dim == 128
                        and self.rotary_dim in (0, 64)
                    ):
                        new_pooled = qwen4_qsa_pool_aligned(
                            partial[:, : n_new * self.idx_compress, :],
                            self.idx_k_norm.weight_plus_1,
                            block_offset=n_pooled,
                            compress_ratio=self.idx_compress,
                            rotary_dim=self.rotary_dim,
                            rope_theta=self.rope_theta,
                            eps=self.idx_k_norm.eps,
                        )
                    else:
                        blk_k = partial[:, : n_new * self.idx_compress, :].reshape(B, n_new, self.idx_compress, self.idx_head_dim)
                        new_pooled = self.idx_k_norm(mx.mean(blk_k.astype(mx.float32), axis=2).astype(partial.dtype))
                        new_pooled = mx.fast.rope(
                            new_pooled[:, None, :, :],
                            dims=self.rotary_dim,
                            traditional=False,
                            base=self.rope_theta,
                            scale=float(self.idx_compress),
                            offset=n_pooled,
                        )[:, 0, :, :]
                    step_blocks = 256
                    need_blocks = n_pooled + n_new
                    if pooled_keys is None or need_blocks > int(pooled_keys.shape[1]):
                        cur_cap = int(pooled_keys.shape[1]) if pooled_keys is not None else 0
                        # Bounded geometric growth (double up to +2048 blocks) to avoid O(N^2) realloc copies at 32K-128K
                        geom_cap = min(cur_cap * 2, cur_cap + 2048) if cur_cap > 0 else step_blocks
                        target_cap = max(need_blocks, geom_cap)
                        new_cap = ((target_cap + step_blocks - 1) // step_blocks) * step_blocks
                        new_buf = mx.zeros((B, new_cap, self.idx_head_dim), dtype=new_pooled.dtype)
                        if pooled_keys is not None and n_pooled > 0:
                            new_buf[:, :n_pooled, :] = pooled_keys[:, :n_pooled, :]
                        pooled_keys = new_buf
                    pooled_keys[:, n_pooled : n_pooled + n_new, :] = new_pooled
                    n_pooled += n_new
                    idx_cache["pooled_keys"] = pooled_keys
                    idx_cache["n_pooled"] = n_pooled
                idx_cache["partial_keys"] = partial[:, n_new * self.idx_compress :, :] if rem > 0 else None

            if kv_len <= budget:
                return None, 0
            n_blocks = int(idx_cache["n_pooled"])
            pooled_k = idx_cache["pooled_keys"][:, :n_blocks, :]  # (B, n_blocks, 128)
            return pooled_k, n_blocks

        if offset > 0:
            raise ValueError(
                f"QSA attention with nonzero KV cache offset ({offset}) requires a matching idx_cache "
                "to reconstruct historical pooled keys."
            )
        if kv_len <= budget:
            return None, 0
        n_blocks = kv_len // self.idx_compress
        if (
            qwen4_qsa_fast_indexer_enabled()
            and self.idx_head_dim == 128
            and self.rotary_dim in (0, 64)
        ):
            pooled_k = qwen4_qsa_pool_aligned(
                raw_k_cur[:, : n_blocks * self.idx_compress, :],
                self.idx_k_norm.weight_plus_1,
                block_offset=0,
                compress_ratio=self.idx_compress,
                rotary_dim=self.rotary_dim,
                rope_theta=self.rope_theta,
                eps=self.idx_k_norm.eps,
            )
        else:
            blk_k = raw_k_cur[:, : n_blocks * self.idx_compress, :].reshape(B, n_blocks, self.idx_compress, self.idx_head_dim)
            pooled_k = self.idx_k_norm(mx.mean(blk_k.astype(mx.float32), axis=2).astype(raw_k_cur.dtype))
            pooled_k = mx.fast.rope(
                pooled_k[:, None, :, :],
                dims=self.rotary_dim,
                traditional=False,
                base=self.rope_theta,
                scale=float(self.idx_compress),
                offset=0,
            )[:, 0, :, :]
        return pooled_k, n_blocks

    def _compute_qsa_top_blocks_fast(
        self,
        hidden_states_q: mx.array,
        q_offset: int,
        pooled_k: mx.array,
        n_blocks: int,
        *,
        budget: int,
    ) -> mx.array:
        """Compute exact ascending causal `top_blocks [B, L_q, k_sel]` int32 (with `-1` sentinels)."""
        B, L_q, _ = hidden_states_q.shape
        idx_q_w_t, _ = self._get_index_qk_weights_t()
        idx_q_raw = mx.matmul(hidden_states_q, idx_q_w_t)
        k_sel = min(max(1, int(budget) // self.idx_compress), n_blocks)
        if (
            qwen4_qsa_fast_indexer_enabled()
            and self.idx_n_heads == 4
            and self.idx_head_dim == 128
            and self.rotary_dim == 64
        ):
            idx_q = qwen4_qsa_index_query_norm_rope(
                idx_q_raw,
                self.idx_q_norm.weight_plus_1,
                q_offset,
                rotary_dim=self.rotary_dim,
                rope_theta=self.rope_theta,
                eps=self.idx_q_norm.eps,
            )
            return qwen4_qsa_indexer_select(
                idx_q,
                pooled_k,
                q_offset,
                top_k=k_sel,
                compress_ratio=self.idx_compress,
            )
        idx_q = idx_q_raw.reshape(B, L_q, self.idx_n_heads, self.idx_head_dim)
        idx_q = self.idx_q_norm(idx_q).transpose(0, 2, 1, 3)
        idx_q = mx.fast.rope(idx_q, dims=self.rotary_dim, traditional=False, base=self.rope_theta, scale=1.0, offset=q_offset)
        idx_q = idx_q.transpose(0, 2, 1, 3)
        scores = mx.matmul(idx_q.astype(mx.float32), pooled_k.astype(mx.float32)[:, None, :, :].swapaxes(-1, -2))
        scores = mx.sum(mx.maximum(scores, 0.0), axis=2) / math.sqrt(float(self.idx_head_dim))
        q_pos = mx.arange(q_offset, q_offset + L_q, dtype=mx.int32)[:, None]
        blk_end = (mx.arange(n_blocks, dtype=mx.int32) + 1) * self.idx_compress - 1
        scores = mx.where(blk_end[None, :] <= q_pos, scores, -1e9)
        top_blk = mx.argpartition(-scores, kth=k_sel - 1, axis=-1)[..., :k_sel].astype(mx.int32)
        complete_blks = (q_pos + 1) // self.idx_compress
        return mx.where(top_blk < complete_blks[None, :, :], top_blk, mx.array(-1, dtype=mx.int32))

    def _update_qsa_cache_and_scores(
        self,
        hidden_states: mx.array,
        offset: int,
        kv_len: int,
        idx_cache: Optional[Dict[str, Any]],
        *,
        budget: int,
        capture_snapshots: bool = False,
        idx_snap_out: Optional[Dict[str, Any]] = None,
        hidden_states_q: Optional[mx.array] = None,
        q_offset: Optional[int] = None,
    ) -> Tuple[Optional[mx.array], int]:
        """Update incremental QSA pooled-key cache and return raw `(scores[B, L_q, n_blocks], n_blocks)` if `kv_len > budget`."""
        pooled_k, n_blocks = self._update_qsa_pooled_keys_only(
            hidden_states,
            offset,
            kv_len,
            idx_cache,
            budget=budget,
            capture_snapshots=capture_snapshots,
            idx_snap_out=idx_snap_out,
        )
        if pooled_k is None:
            return None, 0

        h_q = hidden_states if hidden_states_q is None else hidden_states_q
        eff_q_off = offset if q_offset is None else int(q_offset)
        B, L_q, _ = h_q.shape
        idx_q_w_t, _ = self._get_index_qk_weights_t()
        idx_q_raw = mx.matmul(h_q, idx_q_w_t)
        if (
            qwen4_qsa_fast_indexer_enabled()
            and self.idx_n_heads == 4
            and self.idx_head_dim == 128
            and self.rotary_dim == 64
        ):
            idx_q = qwen4_qsa_index_query_norm_rope(
                idx_q_raw,
                self.idx_q_norm.weight_plus_1,
                eff_q_off,
                rotary_dim=self.rotary_dim,
                rope_theta=self.rope_theta,
                eps=self.idx_q_norm.eps,
            )
        else:
            idx_q = idx_q_raw.reshape(B, L_q, self.idx_n_heads, self.idx_head_dim)
            idx_q = self.idx_q_norm(idx_q).transpose(0, 2, 1, 3)
            idx_q = mx.fast.rope(idx_q, dims=self.rotary_dim, traditional=False, base=self.rope_theta, scale=1.0, offset=eff_q_off)
            idx_q = idx_q.transpose(0, 2, 1, 3)  # (B, L_q, 4, 128)

        # Scores: (B, L_q, n_blocks)
        scores = mx.matmul(idx_q.astype(mx.float32), pooled_k.astype(mx.float32)[:, None, :, :].swapaxes(-1, -2))
        scores = mx.sum(mx.maximum(scores, 0.0), axis=2) / math.sqrt(float(self.idx_head_dim))
        return scores, n_blocks

    def _compute_qsa_mask(
        self,
        hidden_states: mx.array,
        offset: int,
        kv_len: int,
        idx_cache: Optional[Dict[str, Any]],
        *,
        capture_snapshots: bool = False,
        idx_snap_out: Optional[Dict[str, Any]] = None,
        return_top_blocks: bool = False,
        hidden_states_q: Optional[mx.array] = None,
        q_offset: Optional[int] = None,
    ) -> Any:
        """Exact QSA block indexer with incremental pooled+normed+RoPE'd block cache. Fast-paths when `kv_len <= indexer_budget`."""
        h_q = hidden_states if hidden_states_q is None else hidden_states_q
        eff_q_off = offset if q_offset is None else int(q_offset)
        B, L_q, _ = h_q.shape
        if return_top_blocks:
            pooled_k, n_blocks = self._update_qsa_pooled_keys_only(
                hidden_states,
                offset,
                kv_len,
                idx_cache,
                budget=self.idx_budget,
                capture_snapshots=capture_snapshots,
                idx_snap_out=idx_snap_out,
            )
            if pooled_k is None:
                return None, None
            top_blk = self._compute_qsa_top_blocks_fast(
                h_q, eff_q_off, pooled_k, n_blocks, budget=self.idx_budget
            )
            return None, top_blk

        scores, n_blocks = self._update_qsa_cache_and_scores(
            hidden_states,
            offset,
            kv_len,
            idx_cache,
            budget=self.idx_budget,
            capture_snapshots=capture_snapshots,
            idx_snap_out=idx_snap_out,
            hidden_states_q=h_q,
            q_offset=eff_q_off,
        )
        if scores is None:
            return None

        # Causal mask on blocks + top-k selection per query
        q_pos = mx.arange(eff_q_off, eff_q_off + L_q, dtype=mx.int32)[:, None]
        blk_end = (mx.arange(n_blocks, dtype=mx.int32) + 1) * self.idx_compress - 1
        scores = mx.where(blk_end[None, :] <= q_pos, scores, -1e9)

        # Select top `block_topk` blocks via argpartition
        k_sel = min(self.idx_block_topk, n_blocks)
        top_blk = mx.argpartition(-scores, kth=k_sel - 1, axis=-1)[..., :k_sel]  # (B, L_q, k_sel)
        # Build boolean token mask (B, 1, L_q, kv_len)
        blk_mask = mx.zeros((B, L_q, n_blocks), dtype=mx.bool_)
        # Scatter True at selected blocks
        b_idx = mx.arange(B)[:, None, None]
        l_idx = mx.arange(L_q)[None, :, None]
        blk_mask = blk_mask.at[b_idx, l_idx, top_blk].add(True)
        tok_mask = mx.repeat(blk_mask, self.idx_compress, axis=-1)
        if n_blocks * self.idx_compress < kv_len:
            tail = mx.ones((B, L_q, kv_len - n_blocks * self.idx_compress), dtype=mx.bool_)
            tok_mask = mx.concatenate([tok_mask, tail], axis=-1)
        # Combine with causal mask + each query's own incomplete partial block (chunk-boundary invariant!)
        k_pos = mx.arange(kv_len, dtype=mx.int32)[None, :]
        causal = k_pos <= q_pos
        own_partial = (
            (k_pos >= (q_pos // self.idx_compress) * self.idx_compress)
            & ((q_pos % self.idx_compress) != (self.idx_compress - 1))
        )
        return ((tok_mask | own_partial[None, :, :]) & causal[None, :, :])[:, None, :, :]

    def _sparse_prefill_sdpa(
        self,
        queries: mx.array,
        keys: Optional[mx.array],
        values: Optional[mx.array],
        scores: mx.array,
        offset: int,
        kv_len: int,
        eff_budget: int,
        *,
        tq4_cache: Optional[TQ4KVCache] = None,
    ) -> mx.array:
        """Tile-coalesced block-sparse prefill SDPA (`BQ=64`) over `<= eff_budget + BQ + C - 1` KV tokens.

        Preserves exact causal masking and every query's own incomplete partial block while
        avoiding dense `(B, 1, L, kv_len)` boolean masks and full `kv_len` KV scans.
        """
        B = int(queries.shape[0])
        L = int(queries.shape[2])
        C = int(self.idx_compress)
        eff_block_topk = max(1, int(eff_budget) // C)
        bq = 64

        def _slice_prefix_kv(end_len: int) -> Tuple[mx.array, mx.array]:
            if tq4_cache is not None:
                assert (
                    tq4_cache.k_codes is not None
                    and tq4_cache.k_scales is not None
                    and tq4_cache.v_codes is not None
                    and tq4_cache.v_scales is not None
                )
                k_pre = tq4_unpack(
                    tq4_cache.k_codes[:, :, :end_len, :],
                    tq4_cache.k_scales[:, :, :end_len, :],
                    out_dtype=queries.dtype,
                )
                v_pre = tq4_unpack(
                    tq4_cache.v_codes[:, :, :end_len, :],
                    tq4_cache.v_scales[:, :, :end_len, :],
                    out_dtype=queries.dtype,
                )
                return k_pre, v_pre
            assert keys is not None and values is not None
            return keys[:, :, :end_len, :], values[:, :, :end_len, :]

        def _gather_kv(idx_2d: mx.array) -> Tuple[mx.array, mx.array]:
            if tq4_cache is not None:
                assert (
                    tq4_cache.k_codes is not None
                    and tq4_cache.k_scales is not None
                    and tq4_cache.v_codes is not None
                    and tq4_cache.v_scales is not None
                )
                if B == 1:
                    idx_1d = idx_2d[0]
                    return (
                        tq4_unpack(
                            mx.take(tq4_cache.k_codes, idx_1d, axis=2),
                            mx.take(tq4_cache.k_scales, idx_1d, axis=2),
                            out_dtype=queries.dtype,
                        ),
                        tq4_unpack(
                            mx.take(tq4_cache.v_codes, idx_1d, axis=2),
                            mx.take(tq4_cache.v_scales, idx_1d, axis=2),
                            out_dtype=queries.dtype,
                        ),
                    )
                k_list, v_list = [], []
                for bi in range(B):
                    idx_1d = idx_2d[bi]
                    k_list.append(
                        tq4_unpack(
                            mx.take(tq4_cache.k_codes[bi : bi + 1], idx_1d, axis=2),
                            mx.take(tq4_cache.k_scales[bi : bi + 1], idx_1d, axis=2),
                            out_dtype=queries.dtype,
                        )
                    )
                    v_list.append(
                        tq4_unpack(
                            mx.take(tq4_cache.v_codes[bi : bi + 1], idx_1d, axis=2),
                            mx.take(tq4_cache.v_scales[bi : bi + 1], idx_1d, axis=2),
                            out_dtype=queries.dtype,
                        )
                    )
                return mx.concatenate(k_list, axis=0), mx.concatenate(v_list, axis=0)
            assert keys is not None and values is not None
            if B == 1:
                idx_1d = idx_2d[0]
                return mx.take(keys, idx_1d, axis=2), mx.take(values, idx_1d, axis=2)
            k_list = [mx.take(keys[bi : bi + 1], idx_2d[bi], axis=2) for bi in range(B)]
            v_list = [mx.take(values[bi : bi + 1], idx_2d[bi], axis=2) for bi in range(B)]
            return mx.concatenate(k_list, axis=0), mx.concatenate(v_list, axis=0)

        attn_parts: List[mx.array] = []
        # Exact dense causal prefix for any queries with q_pos < eff_budget
        n_dense = max(0, min(L, int(eff_budget) - offset))
        if n_dense > 0:
            k_pre, v_pre = _slice_prefix_kv(offset + n_dense)
            pre_mask = None if n_dense == 1 else "causal"
            attn_parts.append(
                _sdpa_prefill_maybe_fused(
                    queries[:, :, :n_dense, :], k_pre, v_pre, scale=self.scale, mask=pre_mask
                )
            )

        blk_offs = mx.arange(C, dtype=mx.int32)[None, None, :]
        for l0 in range(n_dense, L, bq):
            l1 = min(l0 + bq, L)
            tile_len = l1 - l0
            q_start = offset + l0
            q_end = offset + l1 - 1
            tile_blk_start = q_start // C
            local_tok_start = tile_blk_start * C
            q_tile = queries[:, :, l0:l1, :]
            tile_mask = None if tile_len == 1 else "causal"

            if tile_blk_start <= eff_block_topk:
                k_tile, v_tile = _slice_prefix_kv(q_end + 1)
            else:
                # Strictly causal historical block selection using ONLY tile anchor query `l0`
                # (position `q_start <= q_pos` for every query in `[l0, l1)`), preventing any
                # future token `> q_start` from influencing earlier queries inside the same tile.
                tile_scores = scores[:, l0, :tile_blk_start]  # (B, tile_blk_start)
                top_blk = mx.argpartition(-tile_scores, kth=eff_block_topk - 1, axis=-1)[:, :eff_block_topk]
                top_blk = mx.sort(top_blk, axis=-1).astype(mx.int32)
                past_tok_idx = (top_blk[:, :, None] * C + blk_offs).reshape(B, eff_block_topk * C)
                local_idx = mx.broadcast_to(
                    mx.arange(local_tok_start, q_end + 1, dtype=mx.int32)[None, :],
                    (B, q_end + 1 - local_tok_start),
                )
                all_idx = mx.concatenate([past_tok_idx, local_idx], axis=-1)
                k_tile, v_tile = _gather_kv(all_idx)

            attn_parts.append(
                _sdpa_prefill_maybe_fused(
                    q_tile, k_tile, v_tile, scale=self.scale, mask=tile_mask
                )
            )

        return attn_parts[0] if len(attn_parts) == 1 else mx.concatenate(attn_parts, axis=2)

    def _compute_qsa_tree_top_blocks(
        self,
        hidden_states: mx.array,
        offset: int,
        kv_len: int,
        idx_cache: Optional[Dict[str, Any]],
        depths: Sequence[int],
        *,
        capture_snapshots: bool = False,
        idx_snap_out: Optional[Dict[str, Any]] = None,
    ) -> Optional[mx.array]:
        """Compute historical QSA `top_blocks` for a speculative tree WITHOUT pooling tree tokens."""
        B, L, _ = hidden_states.shape
        idx_q_w_t, idx_k_w_t = self._get_index_qk_weights_t()
        raw_k_cur = mx.matmul(hidden_states, idx_k_w_t)  # (B, L, 128)

        # Flush historical pending chunks strictly < offset BEFORE snapshotting when sparse or pending queue grows.
        if idx_cache is not None and (
            kv_len > self.idx_budget or len(idx_cache.get("pending_chunks") or ()) >= 16
        ):
            pending = idx_cache.get("pending_chunks")
            if pending:
                prev_partial = idx_cache.get("partial_keys")
                parts = ([prev_partial] if prev_partial is not None else []) + list(pending)
                partial = parts[0] if len(parts) == 1 else mx.concatenate(parts, axis=1)
                pending.clear()
                n_pooled = int(idx_cache.get("n_pooled", 0))
                n_avail = int(partial.shape[1])
                n_new = n_avail // self.idx_compress
                rem = n_avail - n_new * self.idx_compress
                pooled_keys = idx_cache.get("pooled_keys")
                if n_new > 0:
                    if (
                        qwen4_qsa_fast_indexer_enabled()
                        and self.idx_head_dim == 128
                        and self.rotary_dim in (0, 64)
                    ):
                        new_pooled = qwen4_qsa_pool_aligned(
                            partial[:, : n_new * self.idx_compress, :],
                            self.idx_k_norm.weight_plus_1,
                            block_offset=n_pooled,
                            compress_ratio=self.idx_compress,
                            rotary_dim=self.rotary_dim,
                            rope_theta=self.rope_theta,
                            eps=self.idx_k_norm.eps,
                        )
                    else:
                        blk_k = partial[:, : n_new * self.idx_compress, :].reshape(
                            B, n_new, self.idx_compress, self.idx_head_dim
                        )
                        new_pooled = self.idx_k_norm(
                            mx.mean(blk_k.astype(mx.float32), axis=2).astype(partial.dtype)
                        )
                        new_pooled = mx.fast.rope(
                            new_pooled[:, None, :, :],
                            dims=self.rotary_dim,
                            traditional=False,
                            base=self.rope_theta,
                            scale=float(self.idx_compress),
                            offset=n_pooled,
                        )[:, 0, :, :]
                    step_blocks = 256
                    need_blocks = n_pooled + n_new
                    if pooled_keys is None or need_blocks > int(pooled_keys.shape[1]):
                        cur_cap = int(pooled_keys.shape[1]) if pooled_keys is not None else 0
                        geom_cap = min(cur_cap * 2, cur_cap + 2048) if cur_cap > 0 else step_blocks
                        target_cap = max(need_blocks, geom_cap)
                        new_cap = ((target_cap + step_blocks - 1) // step_blocks) * step_blocks
                        new_buf = mx.zeros((B, new_cap, self.idx_head_dim), dtype=new_pooled.dtype)
                        if pooled_keys is not None and n_pooled > 0:
                            new_buf[:, :n_pooled, :] = pooled_keys[:, :n_pooled, :]
                        pooled_keys = new_buf
                    pooled_keys[:, n_pooled : n_pooled + n_new, :] = new_pooled
                    n_pooled += n_new
                    idx_cache["pooled_keys"] = pooled_keys
                    idx_cache["n_pooled"] = n_pooled
                idx_cache["partial_keys"] = partial[:, n_new * self.idx_compress :, :] if rem > 0 else None

        if capture_snapshots and idx_snap_out is not None and idx_cache is not None:
            idx_snap_out["is_tree"] = True
            idx_snap_out["prev_offset"] = int(offset)
            idx_snap_out["base_pooled"] = int(idx_cache.get("n_pooled", 0))
            idx_snap_out["prev_partial"] = idx_cache.get("partial_keys")
            idx_snap_out["prev_pending"] = list(idx_cache.get("pending_chunks") or ())
            idx_snap_out["tree_raw_k"] = raw_k_cur
            idx_snap_out["compress"] = int(self.idx_compress)

        if kv_len <= self.idx_budget or idx_cache is None:
            return None

        n_blocks = int(idx_cache.get("n_pooled", 0))
        if n_blocks <= self.idx_block_topk:
            # Every completed historical block fits within top-k -> exact dense over history + tree_mask!
            return None

        pooled_k = idx_cache["pooled_keys"][:, :n_blocks, :]  # (B, n_blocks, 128)
        idx_q_raw = mx.matmul(hidden_states, idx_q_w_t)
        idx_q_n = self.idx_q_norm(
            idx_q_raw.reshape(B, L, self.idx_n_heads, self.idx_head_dim)
        ).transpose(0, 2, 1, 3)  # (B, H_idx, L, D_idx)
        # Apply exact per-node NeoX RoPE at `offset + depths[t]`
        if self.rotary_dim > 0:
            half = self.rotary_dim // 2
            pos = mx.array([offset + int(d) for d in depths], dtype=mx.float32)[:, None]
            inv_freq = mx.exp(
                -math.log(self.rope_theta)
                * (2.0 * mx.arange(half, dtype=mx.float32) / float(self.rotary_dim))
            )
            ang = pos * inv_freq[None, :]
            c_r = mx.cos(ang)[None, None, :, :]
            s_r = mx.sin(ang)[None, None, :, :]
            q_f = idx_q_n.astype(mx.float32)
            q1 = q_f[..., :half]
            q2 = q_f[..., half : self.rotary_dim]
            q_rot = mx.concatenate([q1 * c_r - q2 * s_r, q2 * c_r + q1 * s_r], axis=-1)
            idx_q = mx.concatenate([q_rot, q_f[..., self.rotary_dim :]], axis=-1).astype(idx_q_n.dtype)
        else:
            idx_q = idx_q_n
        idx_q = idx_q.transpose(0, 2, 1, 3)  # (B, L, H_idx, D_idx)

        k_sel = min(self.idx_block_topk, n_blocks)
        if qwen4_qsa_fast_indexer_enabled() and self.idx_n_heads == 4 and self.idx_head_dim == 128:
            return qwen4_qsa_indexer_select(
                idx_q,
                pooled_k,
                offset,
                top_k=k_sel,
                compress_ratio=self.idx_compress,
            )
        scores = mx.matmul(
            idx_q.astype(mx.float32),
            pooled_k.astype(mx.float32)[:, None, :, :].swapaxes(-1, -2),
        )
        scores = mx.sum(mx.maximum(scores, 0.0), axis=2) / math.sqrt(float(self.idx_head_dim))
        top_blk = mx.argpartition(-scores, kth=k_sel - 1, axis=-1)[..., :k_sel].astype(mx.int32)
        return mx.sort(top_blk, axis=-1)

    def _build_tree_bool_mask(
        self,
        ancestor_masks: Sequence[int],
        past_len: int,
        kv_len: int,
        top_blocks: Optional[mx.array],
    ) -> mx.array:
        """Reference `(1, 1, L, kv_len)` boolean tree attention mask (dense or sparse + tree)."""
        L = len(ancestor_masks)
        tree_mat = np.zeros((L, L), dtype=np.bool_)
        for i, m in enumerate(ancestor_masks):
            mi = int(m)
            for j in range(L):
                if (mi >> j) & 1:
                    tree_mat[i, j] = True
        tree_part = mx.array(tree_mat)[None, None, :, :]  # (1, 1, L, L)
        if past_len == 0:
            return tree_part
        if top_blocks is None:
            hist_part = mx.ones((1, 1, L, past_len), dtype=mx.bool_)
            return mx.concatenate([hist_part, tree_part], axis=-1)
        tb = top_blocks
        if tb.ndim == 3:
            tb = tb[0]
        comp = int(self.idx_compress)
        n_complete = past_len // comp
        hist_mat = np.zeros((L, past_len), dtype=np.bool_)
        tb_np = np.asarray(tb, dtype=np.int32)
        for i in range(L):
            for blk in tb_np[i].tolist():
                if 0 <= blk < n_complete:
                    hist_mat[i, blk * comp : (blk + 1) * comp] = True
            if n_complete * comp < past_len:
                hist_mat[i, n_complete * comp : past_len] = True
        hist_part = mx.array(hist_mat)[None, None, :, :]
        return mx.concatenate([hist_part, tree_part], axis=-1)

    def __call__(
        self,
        hidden_states: mx.array,
        mask: Optional[Any] = None,
        cache: Optional[Union[KVCache, TQ4KVCache]] = None,
        idx_cache: Optional[Dict[str, Any]] = None,
        use_fused: bool = True,
        return_rot: bool = False,
        x_rot_in: Optional[mx.array] = None,
        *,
        capture_snapshots: bool = False,
        idx_snap_out: Optional[Dict[str, Any]] = None,
        last_only: bool = False,
        tree_plan: Optional[Any] = None,
    ) -> mx.array:
        B, L, _ = hidden_states.shape
        assert self.q_proj is not None and self.k_proj is not None and self.v_proj is not None and self.o_proj is not None
        is_tree = bool(tree_plan is not None and getattr(tree_plan, "is_tree", False))

        # Share input Basis_2048 ONCE across q, k, v!
        prefill_rot_dtype = (
            mx.float16
            if (qwen4_fp16_prefill_enabled() or qwen4_fused_prefill_mma_enabled())
            else mx.bfloat16
        )
        x_rot = x_rot_in if x_rot_in is not None else self.basis_in.apply_last(
            hidden_states, out_dtype=mx.float32 if B * L <= 8 else prefill_rot_dtype
        )

        # Wave 1.2: Layer-39 `last_only=True` skips Q/SDPA/gate/O on rows 0..L-2 while caching ALL L K/V + index keys!
        narrow_q = bool(last_only and L > 1 and not capture_snapshots and not is_tree)
        L_q = 1 if narrow_q else L
        offset = cache.offset if cache is not None else 0
        q_offset = (offset + L - 1) if narrow_q else offset
        h_q = hidden_states[:, -1:, :] if narrow_q else hidden_states

        k_flat = self.k_proj(x_rot, apply_right=False, apply_left=True, out_dtype=hidden_states.dtype)
        v_flat = self.v_proj(x_rot, apply_right=False, apply_left=True, out_dtype=hidden_states.dtype)
        if narrow_q:
            q_out = self.q_proj(x_rot[:, -1:, :], apply_right=False, apply_left=True, out_dtype=hidden_states.dtype)
            q_split = q_out.reshape(B, 1, self.num_heads, self.head_dim * 2)
            queries, gate = mx.split(q_split, 2, axis=-1)
            gate = gate.reshape(B, 1, self.num_heads * self.head_dim)
            queries = self.q_norm(queries).transpose(0, 2, 1, 3)
            queries = mx.fast.rope(queries, dims=self.rotary_dim, traditional=False, base=self.rope_theta, scale=1.0, offset=q_offset)
            keys = self.k_norm(k_flat.reshape(B, L, self.num_kv_heads, self.head_dim)).transpose(0, 2, 1, 3)
            keys = mx.fast.rope(keys, dims=self.rotary_dim, traditional=False, base=self.rope_theta, scale=1.0, offset=offset)
            values = v_flat.reshape(B, L, self.num_kv_heads, self.head_dim).transpose(0, 2, 1, 3)
            mask = None
        else:
            q_out = self.q_proj(x_rot, apply_right=False, apply_left=True, out_dtype=hidden_states.dtype)
            if is_tree and use_fused and 1 <= L <= 16:
                queries, keys, gate = fused_qknorm_rope_multi(
                    q_out, k_flat, self.q_norm.weight_plus_1, self.k_norm.weight_plus_1,
                    self.q_norm.eps, offset, rope_theta=self.rope_theta,
                    num_q_heads=self.num_heads, num_kv_heads=self.num_kv_heads,
                    head_dim=self.head_dim, rotary_dim=self.rotary_dim,
                    depths=tree_plan.depths,
                )
                values = v_flat.reshape(B, L, self.num_kv_heads, self.head_dim).transpose(0, 2, 1, 3)
            elif is_tree:
                q_split = q_out.reshape(B, L, self.num_heads, self.head_dim * 2)
                queries, gate = mx.split(q_split, 2, axis=-1)
                gate = gate.reshape(B, L, self.num_heads * self.head_dim)
                queries = self.q_norm(queries).transpose(0, 2, 1, 3)
                keys = self.k_norm(k_flat.reshape(B, L, self.num_kv_heads, self.head_dim)).transpose(0, 2, 1, 3)
                values = v_flat.reshape(B, L, self.num_kv_heads, self.head_dim).transpose(0, 2, 1, 3)
                q_parts = [
                    mx.fast.rope(
                        queries[:, :, t : t + 1, :],
                        dims=self.rotary_dim,
                        traditional=False,
                        base=self.rope_theta,
                        scale=1.0,
                        offset=offset + int(tree_plan.depths[t]),
                    )
                    for t in range(L)
                ]
                k_parts = [
                    mx.fast.rope(
                        keys[:, :, t : t + 1, :],
                        dims=self.rotary_dim,
                        traditional=False,
                        base=self.rope_theta,
                        scale=1.0,
                        offset=offset + int(tree_plan.depths[t]),
                    )
                    for t in range(L)
                ]
                queries = mx.concatenate(q_parts, axis=2)
                keys = mx.concatenate(k_parts, axis=2)
            elif use_fused and L == 1:
                queries, keys, gate = fused_qknorm_rope_decode(
                    q_out, k_flat, self.q_norm.weight_plus_1, self.k_norm.weight_plus_1,
                    self.q_norm.eps, offset, rope_theta=self.rope_theta,
                    num_q_heads=self.num_heads, num_kv_heads=self.num_kv_heads,
                    head_dim=self.head_dim, rotary_dim=self.rotary_dim,
                )
                values = v_flat.reshape(B, 1, self.num_kv_heads, self.head_dim).transpose(0, 2, 1, 3)
            elif use_fused and 2 <= L <= 16384:
                queries, keys, gate = fused_qknorm_rope_multi(
                    q_out, k_flat, self.q_norm.weight_plus_1, self.k_norm.weight_plus_1,
                    self.q_norm.eps, offset, rope_theta=self.rope_theta,
                    num_q_heads=self.num_heads, num_kv_heads=self.num_kv_heads,
                    head_dim=self.head_dim, rotary_dim=self.rotary_dim,
                )
                values = v_flat.reshape(B, L, self.num_kv_heads, self.head_dim).transpose(0, 2, 1, 3)
            else:
                q_split = q_out.reshape(B, L, self.num_heads, self.head_dim * 2)
                queries, gate = mx.split(q_split, 2, axis=-1)
                gate = gate.reshape(B, L, self.num_heads * self.head_dim)
                queries = self.q_norm(queries).transpose(0, 2, 1, 3)
                keys = self.k_norm(k_flat.reshape(B, L, self.num_kv_heads, self.head_dim)).transpose(0, 2, 1, 3)
                values = v_flat.reshape(B, L, self.num_kv_heads, self.head_dim).transpose(0, 2, 1, 3)
                queries = mx.fast.rope(queries, dims=self.rotary_dim, traditional=False, base=self.rope_theta, scale=1.0, offset=offset)
                keys = mx.fast.rope(keys, dims=self.rotary_dim, traditional=False, base=self.rope_theta, scale=1.0, offset=offset)

        if cache is not None and idx_cache is not None:
            n_pooled_cur = int(idx_cache.get("n_pooled", 0))
            prev_partial_cur = idx_cache.get("partial_keys")
            pending_cur = idx_cache.get("pending_chunks") or ()
            rep_len = (
                n_pooled_cur * self.idx_compress
                + (int(prev_partial_cur.shape[1]) if prev_partial_cur is not None else 0)
                + sum(int(p.shape[1]) for p in pending_cur)
            )
            if rep_len != offset:
                raise ValueError(
                    f"QSA indexer cache length ({rep_len}) does not match KV cache offset ({offset}); "
                    "resuming or trimming KV cache without a matching indexer cache is unsupported."
                )

        mask_is_causal = (mask is None) or (isinstance(mask, str) and mask == "causal")
        use_sparse_prefill = (
            (L_q > 1)
            and (not capture_snapshots)
            and mask_is_causal
            and qsa_sparse_prefill_enabled()
        )
        std_qsa_geom = (
            B == 1
            and self.num_heads == 16
            and self.num_kv_heads == 2
            and self.head_dim == 256
        )
        gate_fused = False

        if is_tree:
            tree_mask_mx = mx.array(tree_plan.ancestor_masks, dtype=mx.uint32)
            if isinstance(cache, TQ4KVCache):
                raw_kv = (keys, values)
                kv_len = int(cache.update(keys, values))
                top_blk = self._compute_qsa_tree_top_blocks(
                    hidden_states,
                    offset,
                    kv_len,
                    idx_cache,
                    tree_plan.depths,
                    capture_snapshots=capture_snapshots,
                    idx_snap_out=idx_snap_out,
                )
                pass_gate = gate if (std_qsa_geom and L_q >= 2) else None
                attn = cache.quantized_sdpa(
                    queries,
                    scale=self.scale,
                    mask=None,
                    top_blocks=top_blk,
                    compress_ratio=self.idx_compress,
                    raw_kv=raw_kv,
                    past_len=offset,
                    gate=pass_gate,
                    tree_mask=tree_mask_mx,
                )
                gate_fused = pass_gate is not None
            else:
                if cache is not None:
                    keys, values = cache.update_and_fetch(keys, values)
                kv_len = int(keys.shape[2])
                top_blk = self._compute_qsa_tree_top_blocks(
                    hidden_states,
                    offset,
                    kv_len,
                    idx_cache,
                    tree_plan.depths,
                    capture_snapshots=capture_snapshots,
                    idx_snap_out=idx_snap_out,
                )
                if std_qsa_geom and 1 <= L_q <= 16 and top_blk is None and qwen4_direct_vector_sdpa_enabled():
                    pass_gate = gate if L_q >= 2 else None
                    attn = qwen4_direct_vector_sdpa(
                        queries,
                        keys,
                        values,
                        past_len=offset,
                        scale=self.scale,
                        gate=pass_gate,
                        tree_mask=tree_mask_mx,
                    )
                    gate_fused = pass_gate is not None
                elif std_qsa_geom and 1 <= L_q <= 16 and qwen4_qsa_gqa8_attn_enabled():
                    pass_gate = gate if L_q >= 2 else None
                    attn = qwen4_qsa_dense_gqa8_attention(
                        queries,
                        keys,
                        values,
                        past_len=offset,
                        scale=self.scale,
                        top_blocks=top_blk,
                        compress_ratio=self.idx_compress,
                        gate=pass_gate,
                        tree_mask=tree_mask_mx,
                    )
                    gate_fused = pass_gate is not None
                else:
                    eff_tree_mask = self._build_tree_bool_mask(
                        tree_plan.ancestor_masks, offset, kv_len, top_blk
                    )
                    attn = _sdpa_prefill_maybe_fused(
                        queries, keys, values, scale=self.scale, mask=eff_tree_mask
                    )
        elif isinstance(cache, TQ4KVCache):
            raw_kv = (keys, values)
            kv_len = int(cache.update(keys, values))
            want_top_blocks = (
                std_qsa_geom
                and (
                    L_q <= 8
                    or (
                        q_offset > 0
                        and (
                            (L_q <= 64 and tq4_packed_prefill_enabled())
                            or (L_q > 64 and tq4_mma_prefill_enabled())
                        )
                    )
                    or (
                        q_offset == 0
                        and L_q > self.idx_budget
                        and tq4_mma_prefill_enabled()
                    )
                )
            )
            if use_sparse_prefill and not want_top_blocks:
                eff_budget = resolve_qsa_prefill_budget(self.idx_budget, self.idx_compress)
                scores, _n_blks = self._update_qsa_cache_and_scores(
                    hidden_states,
                    offset,
                    kv_len,
                    idx_cache,
                    budget=eff_budget,
                    capture_snapshots=capture_snapshots,
                    idx_snap_out=idx_snap_out,
                    hidden_states_q=h_q,
                    q_offset=q_offset,
                )
                if scores is None:
                    if (
                        std_qsa_geom
                        and q_offset == 0
                        and L_q >= 9
                        and kv_len <= 2048
                        and mask_is_causal
                        and qwen4_causal_softmax_prefill_enabled()
                        and not tq4_exact_cold_parity_enabled()
                    ):
                        attn = qwen4_causal_softmax_prefill_sdpa(
                            queries, raw_kv[0], raw_kv[1], scale=self.scale, past_len=0
                        )
                    else:
                        attn = cache.quantized_sdpa(
                            queries,
                            scale=self.scale,
                            mask=mask,
                            top_blocks=None,
                            compress_ratio=self.idx_compress,
                            raw_kv=raw_kv,
                            past_len=q_offset,
                        )
                else:
                    attn = self._sparse_prefill_sdpa(
                        queries,
                        raw_kv[0] if offset == 0 else None,
                        raw_kv[1] if offset == 0 else None,
                        scores,
                        q_offset,
                        kv_len,
                        eff_budget,
                        tq4_cache=None if offset == 0 else cache,
                    )
            else:
                if want_top_blocks:
                    qsa_mask, top_blk = self._compute_qsa_mask(
                        hidden_states,
                        offset,
                        kv_len,
                        idx_cache,
                        capture_snapshots=capture_snapshots,
                        idx_snap_out=idx_snap_out,
                        return_top_blocks=True,
                        hidden_states_q=h_q,
                        q_offset=q_offset,
                    )
                else:
                    qsa_mask = self._compute_qsa_mask(
                        hidden_states,
                        offset,
                        kv_len,
                        idx_cache,
                        capture_snapshots=capture_snapshots,
                        idx_snap_out=idx_snap_out,
                        hidden_states_q=h_q,
                        q_offset=q_offset,
                    )
                    top_blk = None
                eff_mask = qsa_mask if qsa_mask is not None else mask
                if (
                    std_qsa_geom
                    and q_offset == 0
                    and L_q >= 9
                    and kv_len <= 2048
                    and eff_mask is mask
                    and mask_is_causal
                    and qwen4_causal_softmax_prefill_enabled()
                    and not tq4_exact_cold_parity_enabled()
                ):
                    attn = qwen4_causal_softmax_prefill_sdpa(
                        queries, raw_kv[0], raw_kv[1], scale=self.scale, past_len=0
                    )
                else:
                    pass_gate = gate if (std_qsa_geom and L_q >= 2 and (top_blk is not None or mask_is_causal)) else None
                    attn = cache.quantized_sdpa(
                        queries,
                        scale=self.scale,
                        mask=eff_mask,
                        top_blocks=top_blk,
                        compress_ratio=self.idx_compress,
                        raw_kv=raw_kv,
                        past_len=q_offset,
                        gate=pass_gate,
                    )
                    gate_fused = pass_gate is not None
        else:
            if cache is not None:
                keys, values = cache.update_and_fetch(keys, values)
            kv_len = int(keys.shape[2])
            if use_sparse_prefill:
                eff_budget = resolve_qsa_prefill_budget(self.idx_budget, self.idx_compress)
                scores, _n_blks = self._update_qsa_cache_and_scores(
                    hidden_states,
                    offset,
                    kv_len,
                    idx_cache,
                    budget=eff_budget,
                    capture_snapshots=capture_snapshots,
                    idx_snap_out=idx_snap_out,
                    hidden_states_q=h_q,
                    q_offset=q_offset,
                )
                if scores is None:
                    if (
                        std_qsa_geom
                        and L_q >= 9
                        and kv_len <= 2048
                        and mask_is_causal
                        and qwen4_causal_softmax_prefill_enabled()
                    ):
                        attn = qwen4_causal_softmax_prefill_sdpa(
                            queries, keys, values, scale=self.scale, past_len=q_offset
                        )
                    else:
                        attn = _sdpa_prefill_maybe_fused(
                            queries, keys, values, scale=self.scale, mask=mask
                        )
                else:
                    attn = self._sparse_prefill_sdpa(
                        queries, keys, values, scores, q_offset, kv_len, eff_budget
                    )
            elif (
                std_qsa_geom
                and mask_is_causal
                and (
                    (kv_len <= self.idx_budget and (
                        (1 <= L_q <= 8 and (qwen4_qsa_gqa8_attn_enabled() or qwen4_direct_vector_sdpa_enabled()))
                        or (L_q >= 9 and qwen4_causal_softmax_prefill_enabled())
                    ))
                    or (kv_len > self.idx_budget and (
                        (1 <= L_q <= 8 and (qwen4_qsa_gqa8_attn_enabled() or qwen4_qsa_parallel_decode_enabled()))
                        or (L_q > 8 and qwen4_qsa_sparse_split_enabled())
                    ))
                )
            ):
                _qsa_m, top_blk = self._compute_qsa_mask(
                    hidden_states,
                    offset,
                    kv_len,
                    idx_cache,
                    capture_snapshots=capture_snapshots,
                    idx_snap_out=idx_snap_out,
                    return_top_blocks=True,
                    hidden_states_q=h_q,
                    q_offset=q_offset,
                )
                if top_blk is None:
                    if 1 <= L_q <= 8 and qwen4_direct_vector_sdpa_enabled():
                        pass_gate = gate if L_q >= 2 else None
                        attn = qwen4_direct_vector_sdpa(
                            queries, keys, values, past_len=q_offset, scale=self.scale, gate=pass_gate
                        )
                        gate_fused = pass_gate is not None
                    elif 1 <= L_q <= 8 and qwen4_qsa_gqa8_attn_enabled():
                        pass_gate = gate if L_q >= 2 else None
                        attn = qwen4_qsa_dense_gqa8_attention(
                            queries,
                            keys,
                            values,
                            top_blocks=None,
                            past_len=q_offset,
                            scale=self.scale,
                            compress_ratio=self.idx_compress,
                            gate=pass_gate,
                        )
                        gate_fused = pass_gate is not None
                    elif L_q >= 9 and kv_len <= 2048 and qwen4_causal_softmax_prefill_enabled():
                        attn = qwen4_causal_softmax_prefill_sdpa(
                            queries, keys, values, scale=self.scale, past_len=q_offset
                        )
                    else:
                        attn = _sdpa_prefill_maybe_fused(queries, keys, values, scale=self.scale, mask=mask)
                elif 1 <= L_q <= 8 and qwen4_qsa_gqa8_attn_enabled():
                    pass_gate = gate if L_q >= 2 else None
                    attn = qwen4_qsa_dense_gqa8_attention(
                        queries,
                        keys,
                        values,
                        top_blocks=top_blk,
                        past_len=q_offset,
                        scale=self.scale,
                        compress_ratio=self.idx_compress,
                        gate=pass_gate,
                    )
                    gate_fused = pass_gate is not None
                elif 1 <= L_q <= 8 and qwen4_qsa_parallel_decode_enabled():
                    attn = qwen4_qsa_sparse_decode_parallel(
                        queries, keys, values, top_blk, past_len=q_offset, scale=self.scale, compress_ratio=self.idx_compress
                    )
                elif L_q > 8 and qwen4_qsa_sparse_split_enabled():
                    attn = qwen4_qsa_sparse_prefill_split(
                        queries, keys, values, top_blk, past_len=q_offset, scale=self.scale, compress_ratio=self.idx_compress
                    )
                else:
                    qsa_mask = self._compute_qsa_mask(
                        hidden_states,
                        offset,
                        kv_len,
                        idx_cache,
                        capture_snapshots=capture_snapshots,
                        idx_snap_out=idx_snap_out,
                        hidden_states_q=h_q,
                        q_offset=q_offset,
                    )
                    eff_mask = qsa_mask if qsa_mask is not None else mask
                    attn = _sdpa_prefill_maybe_fused(queries, keys, values, scale=self.scale, mask=eff_mask)
            else:
                qsa_mask = self._compute_qsa_mask(
                    hidden_states,
                    offset,
                    kv_len,
                    idx_cache,
                    capture_snapshots=capture_snapshots,
                    idx_snap_out=idx_snap_out,
                    hidden_states_q=h_q,
                    q_offset=q_offset,
                )
                eff_mask = qsa_mask if qsa_mask is not None else mask
                attn = _sdpa_prefill_maybe_fused(queries, keys, values, scale=self.scale, mask=eff_mask)

        if gate_fused:
            return self.o_proj(attn, apply_right=True, apply_left=not return_rot, out_dtype=hidden_states.dtype)

        attn = attn.transpose(0, 2, 1, 3).reshape(B, L_q, self.num_heads * self.head_dim)
        if use_fused and B == 1 and L_q == 1 and self.num_heads * self.head_dim == 4096:
            attn_rot = fused_qsa_gate_rht4096(attn, gate, self.basis_out_in.signs)
            if return_rot:
                return self.o_proj(attn_rot, apply_right=False, apply_left=False)
            return self.o_proj(attn_rot, apply_right=False, apply_left=True, out_dtype=hidden_states.dtype)
        attn = (attn.astype(mx.float32) * mx.sigmoid(gate.astype(mx.float32))).astype(hidden_states.dtype)
        return self.o_proj(attn, apply_right=True, apply_left=True)


# ==============================================================================
# 6. Sparse MoE Block (256 Routed Experts + 1 Shared Expert)
# ==============================================================================


def _qwen4_gpu_moe_prefill_enabled() -> bool:
    """Return True unless explicitly disabled via `COASTLINE_QWEN4_GPU_MOE_PREFILL=0`."""
    raw = os.environ.get("COASTLINE_QWEN4_GPU_MOE_PREFILL")
    if raw is None:
        return True
    norm = raw.strip().lower()
    if norm in ("", "auto", "1", "true", "yes", "on"):
        return True
    if norm in ("0", "false", "no", "off"):
        return False
    raise ValueError(
        f"Invalid COASTLINE_QWEN4_GPU_MOE_PREFILL={raw!r}; "
        "expected auto, 1/0, true/false, yes/no, or on/off."
    )


def resolve_prefill_moe_topk(default_top_k: int = 8) -> int:
    """Resolve `COASTLINE_PREFILL_MOE_TOPK` (`0`/unset = exact `default_top_k`; `1..default_top_k` = prefill top-K)."""
    raw = os.environ.get("COASTLINE_PREFILL_MOE_TOPK")
    if raw is None or raw.strip().lower() in ("", "0", "off", "false", "auto", "none"):
        return int(default_top_k)
    try:
        val = int(raw.strip())
    except ValueError as exc:
        raise ValueError(
            f"Invalid COASTLINE_PREFILL_MOE_TOPK={raw!r}; expected 0 (disabled) or integer in 1..{default_top_k}."
        ) from exc
    if val == 0:
        return int(default_top_k)
    if val < 1 or val > int(default_top_k):
        raise ValueError(
            f"Invalid COASTLINE_PREFILL_MOE_TOPK={val}; expected 0 or integer in 1..{default_top_k}."
        )
    return val


class Qwen4SparseMoeBlock(nn.Module):
    """256-expert top-8 Coastline MoE (2.00 bpw gate/up + 3.00 bpw down, 8 LUT clusters) + 3.00 bpw shared expert."""

    def __init__(self, config: CoastlineQwen4Config) -> None:
        super().__init__()
        self.num_experts = int(config.num_experts)
        self.top_k = int(config.num_experts_per_tok)
        self.hidden_size = int(config.hidden_size)
        self.inter_size = int(config.moe_intermediate_size)
        self.norm_topk_prob = bool(config.norm_topk_prob)

        # Router & shared expert gate (BF16)
        self.router_weight = mx.zeros((self.num_experts, self.hidden_size), dtype=mx.bfloat16)
        self.shared_gate_weight = mx.zeros((1, self.hidden_size), dtype=mx.bfloat16)

        # Shared expert (3.00 bpw Coastline)
        self.shared_gate: Optional[Qwen4QuantLinear] = None
        self.shared_up: Optional[Qwen4QuantLinear] = None
        self.shared_down: Optional[Qwen4QuantLinear] = None

        # Routed experts packed / SoA buffers
        self.gate_packed: Optional[mx.array] = None  # (256, 4096, 64) uint8
        self.up_packed: Optional[mx.array] = None
        self.down_packed: Optional[mx.array] = None  # (256, 4096, 96) uint8
        self.gate_soa: Optional[mx.array] = None
        self.up_soa: Optional[mx.array] = None
        self.down_soa: Optional[mx.array] = None

        self.gate_alpha: Optional[mx.array] = None  # (256, 512) fp16
        self.up_alpha: Optional[mx.array] = None
        self.down_alpha: Optional[mx.array] = None  # (256, 2048) fp16

        self.gate_luts: Optional[mx.array] = None  # (8, 4096) fp16
        self.up_luts: Optional[mx.array] = None
        self.down_luts: Optional[mx.array] = None
        self.gate_paired_luts: Optional[mx.array] = None
        self.up_paired_luts: Optional[mx.array] = None
        self.down_paired_luts: Optional[mx.array] = None

        self.gate_cid: Optional[mx.array] = None  # (256,) uint8
        self.up_cid: Optional[mx.array] = None
        self.down_cid: Optional[mx.array] = None
        self.gate_cid_list: List[int] = []
        self.up_cid_list: List[int] = []
        self.down_cid_list: List[int] = []

        # Shared Basiss across ALL 256 experts + shared expert!
        self.basis_h_right = get_qwen4_basis(self.hidden_size, BACKBONE_RIGHT_SEED)
        self.basis_h_left = get_qwen4_basis(self.hidden_size, BACKBONE_LEFT_SEED)
        self.basis_i_left = get_qwen4_basis(self.inter_size, BACKBONE_LEFT_SEED)
        self.basis_i_right = get_qwen4_basis(self.inter_size, BACKBONE_RIGHT_SEED)

        self.use_indexed_moe = False
        self.moe_lut_mode = "l1_8k"
        self.moe_down_variant = "reduce"  # "reduce" (Variant A) or "2d" (Variant B)
        self.use_prefill_moe_fp16 = False
        self.use_prefill_moe_hybrid = False
        self._all_experts = mx.arange(self.num_experts, dtype=mx.uint16)
        self._low_mem_prefill = get_host_memory_gib() < 20.0

    def _shared_expert_forward_rot(
        self,
        x_raw: mx.array,
        x_rot: mx.array,
        *,
        s_gate_in: Optional[mx.array] = None,
    ) -> Tuple[mx.array, mx.array]:
        """Compute shared expert in H_2048-rotated output space + scalar gate (avoids 2nd inv_Basis_2048!)."""
        assert self.shared_gate is not None and self.shared_up is not None and self.shared_down is not None
        if x_raw.shape[0] == 1 and self.shared_gate.soa is not None and self.shared_up.soa is not None:
            lm = self.shared_gate.lut_mode if (self.shared_gate.lut_mode != "paired" or self.shared_gate.paired_lut is not None) else "l1_8k"
            if lm in ("tg_32k_4bank", "tg8k"):
                lm = "l1_8k"
            la = self.shared_gate.paired_lut if (lm == "paired" and self.shared_gate.paired_lut is not None) else self.shared_gate.lut
            lb = self.shared_up.paired_lut if (lm == "paired" and self.shared_up.paired_lut is not None) else self.shared_up.lut
            g_rot, u_rot = cquant_dual_gemv_300_soa(
                x_rot,
                self.shared_gate.soa, la, self.shared_gate.row_alpha,
                self.shared_up.soa, lb, self.shared_up.row_alpha,
                self.inter_size, self.hidden_size, lut_mode=lm, num_sg=1,
            )
        else:
            g_rot = self.shared_gate(x_rot, apply_right=False, apply_left=False)
            u_rot = self.shared_up(x_rot, apply_right=False, apply_left=False)
        sh_mid_dtype = (
            mx.float16
            if (qwen4_fp16_prefill_enabled() or qwen4_fused_prefill_mma_enabled())
            else mx.bfloat16
        )
        mid_rot = fused_moe_rht512_swiglu_rht512(
            g_rot.astype(mx.float32),
            u_rot.astype(mx.float32),
            self.basis_i_left.signs,
            self.basis_i_right.signs,
            out_dtype=mx.float32 if x_raw.shape[0] <= 8 else sh_mid_dtype,
        )
        sh_down_rot = self.shared_down(mid_rot, apply_right=False, apply_left=False).astype(mx.float32)
        if s_gate_in is not None:
            s_gate = s_gate_in
        else:
            s_gate = mx.sigmoid(mx.matmul(x_raw, self.shared_gate_weight.T).astype(mx.float32))
        return sh_down_rot, s_gate

    def supports_small_b_fused_hc_inject(self, hidden_states: mx.array, hyper_in: mx.array) -> bool:
        """Return True if `2 <= B*T <= 16` MoE can fuse combine + `inv_Basis_2048` + HC inject in 1 launch."""
        B, T, H = hidden_states.shape
        N_tok = B * T
        return bool(
            2 <= N_tok <= 16
            and (N_tok <= 8 or resolve_prefill_moe_topk(self.top_k) == 8)
            and H == 2048
            and int(hyper_in.shape[-1]) == 8192
            and self.top_k == 8
            and self.num_experts == 256
            and self.gate_soa is not None
            and self.up_soa is not None
            and self.down_soa is not None
            and qwen4_verify_moe_fused_combine_enabled()
        )

    def _forward_small_b_impl(
        self,
        hidden_states: mx.array,
        x_flat: mx.array,
        x_rot: mx.array,
        *,
        hyper_in: Optional[mx.array] = None,
        inj_w: Optional[mx.array] = None,
    ) -> mx.array:
        B, T, H = hidden_states.shape
        use_fused_route = (
            qwen4_verify_moe_fused_route_enabled()
            and x_flat.dtype == mx.bfloat16
            and self.router_weight.dtype == mx.bfloat16
            and self.shared_gate_weight.dtype == mx.bfloat16
            and H % 128 == 0
        )
        if use_fused_route:
            router_logits, s_gate = qwen4_moe_smallb_router_sgate_gemv(
                x_flat, self.router_weight, self.shared_gate_weight, s_gate_dtype=mx.float32
            )
            top_val, n_active_out, slot_e, slot_off, slot_cnt, sorted_tok, tok_row_map = (
                qwen4_moe_smallb_route_and_bucket(router_logits, norm_topk_prob=self.norm_topk_prob)
            )
            sh_down_rot, _ = self._shared_expert_forward_rot(x_flat, x_rot, s_gate_in=s_gate)
            buckets = (n_active_out, slot_e, slot_off, slot_cnt, sorted_tok, tok_row_map)
            top_idx_arg = None
        else:
            sh_down_rot, s_gate = self._shared_expert_forward_rot(x_flat, x_rot)
            router_logits = mx.matmul(x_flat, self.router_weight.T)
            router_probs = mx.softmax(router_logits.astype(mx.float32), axis=-1)
            top_idx_arg = mx.argpartition(-router_probs, kth=self.top_k - 1, axis=-1)[:, : self.top_k]
            top_val = mx.take_along_axis(router_probs, top_idx_arg, axis=-1)
            if self.norm_topk_prob:
                top_val = top_val / mx.sum(top_val, axis=-1, keepdims=True)
            buckets = None
            tok_row_map = None

        if (
            qwen4_verify_moe_fused_combine_enabled()
            and H == 2048
            and buckets is not None
            and tok_row_map is not None
        ):
            d_out = cquant_moe_small_b_gpu_soa(
                _safe_fp16_cast(x_rot),
                None,
                top_val,
                self.basis_i_left.signs,
                self.basis_i_right.signs,
                self.gate_soa, self.gate_luts, self.gate_alpha, self.gate_cid,
                self.up_soa,   self.up_luts,   self.up_alpha,   self.up_cid,
                self.down_soa, self.down_luts, self.down_alpha, self.down_cid,
                buckets=buckets,
                return_d_out=True,
            )
            if hyper_in is not None and inj_w is not None:
                return qwen4_moe_smallb_combine_invbasis_hcinject(
                    d_out,
                    tok_row_map,
                    top_val,
                    sh_down_rot,
                    s_gate,
                    self.basis_h_left.signs,
                    hyper_in,
                    inj_w,
                    fp32_inject_mul=verify_fp32_parity_enabled(),
                )
            sub_out = qwen4_moe_smallb_combine_invbasis(
                d_out,
                tok_row_map,
                top_val,
                sh_down_rot,
                s_gate,
                self.basis_h_left.signs,
                out_dtype=hidden_states.dtype,
            )
            return sub_out.reshape(B, T, H)

        final_rot = cquant_moe_small_b_gpu_soa(
            _safe_fp16_cast(x_rot),
            top_idx_arg,
            top_val,
            self.basis_i_left.signs,
            self.basis_i_right.signs,
            self.gate_soa, self.gate_luts, self.gate_alpha, self.gate_cid,
            self.up_soa,   self.up_luts,   self.up_alpha,   self.up_cid,
            self.down_soa, self.down_luts, self.down_alpha, self.down_cid,
            buckets=buckets,
        )
        comb_rot = final_rot + sh_down_rot * s_gate
        sub_out = self.basis_h_left.apply_last_inv(comb_rot, out_dtype=hidden_states.dtype).reshape(B, T, H)
        if hyper_in is not None and inj_w is not None:
            return fused_hc_residual_inject_8192_small_b(
                hyper_in, sub_out, inj_w, fp32_inject_mul=verify_fp32_parity_enabled()
            )
        return sub_out

    def forward_small_b_with_hc_inject(
        self,
        hidden_states: mx.array,
        hyper_in: mx.array,
        inj_w: mx.array,
    ) -> mx.array:
        """Run `2 <= B*T <= 8` MoE fused end-to-end with `inv_Basis_2048` + 4-stream HC residual inject."""
        B, T, H = hidden_states.shape
        x_flat = hidden_states.reshape(B * T, H)
        x_rot = self.basis_h_right.apply_last(x_flat, out_dtype=mx.float32)
        return self._forward_small_b_impl(hidden_states, x_flat, x_rot, hyper_in=hyper_in, inj_w=inj_w)

    def _shared_expert_forward(self, x_raw: mx.array, x_rot: mx.array) -> mx.array:
        sh_down_rot, s_gate = self._shared_expert_forward_rot(x_raw, x_rot)
        out = self.basis_h_left.apply_last_inv(sh_down_rot, out_dtype=x_raw.dtype)
        return out * s_gate.astype(x_raw.dtype)

    def __call__(self, hidden_states: mx.array) -> mx.array:
        B, T, H = hidden_states.shape
        N_tok = B * T
        x_flat = hidden_states.reshape(N_tok, H)

        # Rotate input ONCE for BOTH routed experts AND shared expert!
        prefill_rot_dtype = (
            mx.float16
            if (self.use_prefill_moe_fp16 or qwen4_fused_moe_mma_enabled())
            else mx.bfloat16
        )
        x_rot = self.basis_h_right.apply_last(x_flat, out_dtype=mx.float32 if N_tok <= 8 else prefill_rot_dtype)

        # Fast single-token indexed MoE path (Rung 2+): combine routed + gated shared BEFORE single inv_Basis_2048!
        if N_tok == 1 and self.use_indexed_moe and self.gate_soa is not None:
            exp_ids, exp_w = fused_moe_router_topk8(x_flat, self.router_weight)
            sh_down_rot, s_gate = self._shared_expert_forward_rot(x_flat, x_rot)

            use_g_luts = self.gate_paired_luts if (self.moe_lut_mode == "paired" and self.gate_paired_luts is not None) else self.gate_luts
            use_u_luts = self.up_paired_luts if (self.moe_lut_mode == "paired" and self.up_paired_luts is not None) else self.up_luts
            use_d_luts = self.down_paired_luts if (self.moe_lut_mode == "paired" and self.down_paired_luts is not None) else self.down_luts
            lm = self.moe_lut_mode if (self.moe_lut_mode != "paired" or self.gate_paired_luts is not None) else "l1_8k"

            g_rot, u_rot = cquant_moe_indexed_gate_up_soa(
                x_rot, exp_ids,
                self.gate_soa, use_g_luts, self.gate_alpha, self.gate_cid,
                self.up_soa, use_u_luts, self.up_alpha, self.up_cid,
                lut_mode=lm, num_sg=1,
            )
            mid_rot = fused_moe_rht512_swiglu_rht512(
                g_rot, u_rot, self.basis_i_left.signs, self.basis_i_right.signs, out_dtype=mx.float32
            )
            if self.moe_down_variant == "2d":
                routed_rot = cquant_moe_indexed_down_2d_soa(
                    mid_rot, exp_ids, exp_w,
                    self.down_soa, use_d_luts, self.down_alpha, self.down_cid,
                    lut_mode=lm, num_sg=2,
                )
            else:
                routed_rot = cquant_moe_indexed_down_reduce_soa(
                    mid_rot, exp_ids, exp_w,
                    self.down_soa, use_d_luts, self.down_alpha, self.down_cid,
                    lut_mode=lm, num_sg=2,
                )
            comb_rot = routed_rot[None, :] + sh_down_rot * s_gate
            return self.basis_h_left.apply_last_inv(comb_rot, out_dtype=hidden_states.dtype).reshape(B, T, H)

        # Zero-sync, 100%-deterministic pure-GPU MoE path for small-batch verification (2 <= N_tok <= 16)
        if (
            2 <= N_tok <= 16
            and (N_tok <= 8 or resolve_prefill_moe_topk(self.top_k) == 8)
            and self.top_k == 8
            and self.num_experts == 256
            and self.gate_soa is not None
            and self.up_soa is not None
            and self.down_soa is not None
        ):
            return self._forward_small_b_impl(hidden_states, x_flat, x_rot)

        # General path (prefill & unindexed fallback):
        if N_tok > 8 and qwen4_fp16_prefill_enabled():
            router_logits = mx.matmul(
                _safe_fp16_cast(x_flat), self.router_weight.astype(mx.float16).T
            )
        else:
            router_logits = mx.matmul(x_flat, self.router_weight.T)
        eff_top_k = resolve_prefill_moe_topk(self.top_k) if N_tok > 8 else self.top_k
        if (
            N_tok > 8
            and self.num_experts == 256
            and 1 <= eff_top_k <= 8
            and qwen4_prefill_fast_route_enabled()
        ):
            top_idx, top_val = qwen4_moe_prefill_softmax_topk(
                router_logits, top_k=eff_top_k, norm_topk_prob=self.norm_topk_prob
            )
        else:
            router_probs = mx.softmax(router_logits.astype(mx.float32), axis=-1)
            # Top-k selection (exact top-8 for decode/verify or when COASTLINE_PREFILL_MOE_TOPK=0)
            top_idx = mx.argpartition(-router_probs, kth=eff_top_k - 1, axis=-1)[:, :eff_top_k]
            top_val = mx.take_along_axis(router_probs, top_idx, axis=-1)
            if self.norm_topk_prob:
                top_val = top_val / mx.sum(top_val, axis=-1, keepdims=True)

        # Opt-in fused dequant-in-register grouped MoE MMA (`COASTLINE_QWEN4_FUSED_MOE_MMA=1`):
        # Zero dense weight expansion, zero CPU sync, works for any N_tok > 8 and eff_top_k in 1..8.
        if (
            N_tok > 8
            and self.gate_soa is not None
            and self.up_soa is not None
            and self.down_soa is not None
            and self.num_experts <= 256
            and self.inter_size == 512
            and H % 256 == 0
            and qwen4_fused_moe_mma_enabled()
        ):
            # Reorder shared expert early so its rotated output + gate fuse directly into weighted_reduce_f4!
            sh_down_rot, s_gate = self._shared_expert_forward_rot(x_flat, x_rot)
            comb_rot = cquant_moe_prefill_mma_soa(
                x_rot,
                top_idx,
                top_val,
                self.basis_i_left.signs,
                self.basis_i_right.signs,
                self.gate_soa, self.gate_luts, self.gate_alpha, self.gate_cid,
                self.up_soa,   self.up_luts,   self.up_alpha,   self.up_cid,
                self.down_soa, self.down_luts, self.down_alpha, self.down_cid,
                sh_down_rot=sh_down_rot,
                s_gate=s_gate,
            )
            return self.basis_h_left.apply_last_inv(comb_rot, out_dtype=hidden_states.dtype).reshape(B, T, H)

        # Long prefill (N_tok >= 512): 100% GPU-side zero-sync 256-expert MoE + single inv_Basis_2048!
        # Eliminates per-layer GPU->CPU `mx.eval(top_idx, top_val)` stalls, NumPy sorting/bucketing,
        # chunk_c=32 dispatch loops, and the 2nd inv_Basis_2048 launch per layer.
        if (
            N_tok >= 512
            and self.gate_soa is not None
            and self.up_soa is not None
            and self.down_soa is not None
            and _qwen4_gpu_moe_prefill_enabled()
        ):
            mm_dtype = mx.float16 if self.use_prefill_moe_fp16 else mx.bfloat16
            x_rot_mm = _safe_fp16_cast(x_rot) if mm_dtype == mx.float16 else x_rot.astype(mm_dtype)
            flat_e = top_idx.reshape(-1)
            order = mx.argsort(flat_e)
            sorted_e = flat_e[order].astype(mx.uint32)
            inv_order = mx.argsort(order)
            xs = x_rot_mm[order // eff_top_k][:, None, :]
            all_e = self._all_experts
            wg = unpack_soa_experts_batch_to_dense_mlx(
                self.gate_soa, self.gate_luts, self.gate_alpha, self.gate_cid,
                all_e, self.inter_size, H, 2.0, mm_dtype,
            )
            g_rot = mx.gather_mm(
                xs, wg.swapaxes(-1, -2), rhs_indices=sorted_e, sorted_indices=True
            )[:, 0, :].astype(mx.float32)
            del wg
            if self._low_mem_prefill:
                mx.eval(g_rot)
            wu = unpack_soa_experts_batch_to_dense_mlx(
                self.up_soa, self.up_luts, self.up_alpha, self.up_cid,
                all_e, self.inter_size, H, 2.0, mm_dtype,
            )
            u_rot = mx.gather_mm(
                xs, wu.swapaxes(-1, -2), rhs_indices=sorted_e, sorted_indices=True
            )[:, 0, :].astype(mx.float32)
            del wu, xs
            mid_rot = fused_moe_rht512_swiglu_rht512(
                g_rot, u_rot, self.basis_i_left.signs, self.basis_i_right.signs, out_dtype=mm_dtype
            )[:, None, :]
            del g_rot, u_rot
            if self._low_mem_prefill:
                mx.eval(mid_rot)
            wd = unpack_soa_experts_batch_to_dense_mlx(
                self.down_soa, self.down_luts, self.down_alpha, self.down_cid,
                all_e, H, self.inter_size, 3.0, mm_dtype,
            )
            d_rot = mx.gather_mm(
                mid_rot, wd.swapaxes(-1, -2), rhs_indices=sorted_e, sorted_indices=True
            )[:, 0, :].astype(mx.float32)
            del wd, mid_rot
            final_rot = mx.sum(
                d_rot[inv_order].reshape(N_tok, eff_top_k, H) * top_val[:, :, None],
                axis=1,
            )
            sh_down_rot, s_gate = self._shared_expert_forward_rot(x_flat, x_rot)
            comb_rot = final_rot + sh_down_rot * s_gate
            return self.basis_h_left.apply_last_inv(comb_rot, out_dtype=hidden_states.dtype).reshape(B, T, H)

        # Fast active-expert-only chunked gather_mm prefill (Rung 4: < 64 MB temp BF16 buffer!)
        if N_tok >= 2 and self.gate_soa is not None:
            mx.eval(top_idx, top_val)
            idx_np = np.asarray(top_idx, dtype=np.int32)
            val_np = np.asarray(top_val, dtype=np.float32)

            flat_e = idx_np.reshape(-1)
            flat_t = np.repeat(np.arange(N_tok, dtype=np.int32), eff_top_k)
            flat_w = val_np.reshape(-1)
            order = np.argsort(flat_e, kind="stable")
            s_e = flat_e[order]
            s_t = flat_t[order]
            s_w = flat_w[order]
            uniq_e, starts, counts = np.unique(s_e, return_index=True, return_counts=True)
            n_active = len(uniq_e)

            use_hybrid = bool(self.use_prefill_moe_hybrid or N_tok <= 8)
            mm_dtype = mx.float16 if (self.use_prefill_moe_fp16 or N_tok <= 8) else mx.bfloat16
            x_rot_mm = _safe_fp16_cast(x_rot) if mm_dtype == mx.float16 else x_rot.astype(mm_dtype)
            final_rot = mx.zeros((N_tok, H), dtype=mx.float32)

            if use_hybrid and mm_dtype == mx.float16:
                row_counts = np.repeat(counts, counts)

                # Bucket 1: small expert groups (1..4 tokens/expert) — pure-register TG8K, zero dense unpack
                m_sm = counts <= 4
                if np.any(m_sm):
                    r_sm = row_counts <= 4
                    st_sm = s_t[r_sm]
                    sw_sm = s_w[r_sm]
                    se_sm = uniq_e[m_sm].astype(np.uint16)
                    sc_sm = counts[m_sm].astype(np.uint16)
                    so_sm = (np.cumsum(counts[m_sm], dtype=np.uint32) - counts[m_sm].astype(np.uint32))
                    t_mx = mx.array(st_sm, dtype=mx.uint32)
                    w_mx = mx.array(sw_sm, dtype=mx.float32)[:, None]
                    te_mx = mx.array(se_sm, dtype=mx.uint16)
                    to_mx = mx.array(so_sm, dtype=mx.uint32)
                    tl_mx = mx.array(sc_sm, dtype=mx.uint16)
                    g_rot, u_rot = cquant_moe_prefill_small_reg_gate_up_soa(
                        x_rot_mm[t_mx], te_mx, to_mx, tl_mx,
                        self.gate_soa, self.gate_luts, self.gate_alpha, self.gate_cid,
                        self.up_soa, self.up_luts, self.up_alpha, self.up_cid,
                    )
                    mid_rot = fused_moe_rht512_swiglu_rht512(
                        g_rot, u_rot, self.basis_i_left.signs, self.basis_i_right.signs, out_dtype=mx.float16
                    )
                    d_rot = cquant_moe_prefill_small_reg_down_soa(
                        mid_rot, te_mx, to_mx, tl_mx,
                        self.down_soa, self.down_luts, self.down_alpha, self.down_cid,
                    )
                    final_rot = final_rot.at[t_mx].add(d_rot * w_mx)

                # Bucket 2: medium expert groups (5..16 tokens/expert) — fused TG8K simdgroup_half8x8, zero dense unpack
                m_md = (counts > 4) & (counts <= 16)
                if np.any(m_md):
                    r_md = (row_counts > 4) & (row_counts <= 16)
                    st_md = s_t[r_md]
                    sw_md = s_w[r_md]
                    p_md = int(len(st_md))
                    se_md = uniq_e[m_md]
                    sc_md = counts[m_md]
                    so_md = np.cumsum(sc_md, dtype=np.uint32) - sc_md.astype(np.uint32)
                    hi = sc_md > 8
                    if np.any(hi):
                        te_np = np.concatenate([se_md, se_md[hi]]).astype(np.uint16)
                        to_np = np.concatenate([so_md, so_md[hi] + np.uint32(8)]).astype(np.uint32)
                        tl_np = np.concatenate([np.minimum(sc_md, 8), sc_md[hi] - 8]).astype(np.uint16)
                    else:
                        te_np = se_md.astype(np.uint16)
                        to_np = so_md.astype(np.uint32)
                        tl_np = sc_md.astype(np.uint16)
                    t_mx = mx.array(st_md, dtype=mx.uint32)
                    w_mx = mx.array(sw_md, dtype=mx.float32)[:, None]
                    te_mx = mx.array(te_np, dtype=mx.uint16)
                    to_mx = mx.array(to_np, dtype=mx.uint32)
                    tl_mx = mx.array(tl_np, dtype=mx.uint16)
                    x_pad = mx.concatenate([x_rot_mm[t_mx], mx.zeros((8, H), dtype=mx.float16)], axis=0)
                    g_rot, u_rot = cquant_moe_prefill_sgmm8_gate_up_soa(
                        x_pad, p_md, te_mx, to_mx, tl_mx,
                        self.gate_soa, self.gate_luts, self.gate_alpha, self.gate_cid,
                        self.up_soa, self.up_luts, self.up_alpha, self.up_cid,
                    )
                    mid_rot = fused_moe_rht512_swiglu_rht512(
                        g_rot, u_rot, self.basis_i_left.signs, self.basis_i_right.signs, out_dtype=mx.float16
                    )
                    mid_pad = mx.concatenate([mid_rot, mx.zeros((8, self.inter_size), dtype=mx.float16)], axis=0)
                    d_rot = cquant_moe_prefill_sgmm8_down_soa(
                        mid_pad, p_md, te_mx, to_mx, tl_mx,
                        self.down_soa, self.down_luts, self.down_alpha, self.down_cid,
                    )
                    final_rot = final_rot.at[t_mx].add(d_rot * w_mx)

                # Bucket 3: large expert groups (> 16 tokens/expert) — chunked unpack + sorted gather_mm
                m_bg = counts > 16
                if np.any(m_bg):
                    r_bg = row_counts > 16
                    s_t = s_t[r_bg]
                    s_w = s_w[r_bg]
                    uniq_e = uniq_e[m_bg]
                    counts = counts[m_bg]
                    starts = np.cumsum(counts, dtype=np.int64) - counts
                    n_active = len(uniq_e)
                else:
                    n_active = 0

            chunk_c = 32
            for c0 in range(0, n_active, chunk_c):
                c1 = min(c0 + chunk_c, n_active)
                e_chunk = uniq_e[c0:c1]
                p0 = int(starts[c0])
                p1 = int(starts[c1 - 1] + counts[c1 - 1])

                t_idx_mx = mx.array(s_t[p0:p1], dtype=mx.uint32)
                w_mx = mx.array(s_w[p0:p1], dtype=mx.float32)[:, None]
                # Local expert index 0..(c1-c0-1) per sorted pair
                local_e = np.repeat(np.arange(c1 - c0, dtype=np.uint32), counts[c0:c1])
                local_e_mx = mx.array(local_e, dtype=mx.uint32)
                e_ids_mx = mx.array(e_chunk.astype(np.uint16))

                x_sub = x_rot_mm[t_idx_mx][:, None, :]  # (P, 1, 2048)

                wg = unpack_soa_experts_batch_to_dense_mlx(
                    self.gate_soa, self.gate_luts, self.gate_alpha, self.gate_cid, e_ids_mx, self.inter_size, H, 2.0, mm_dtype
                )
                wu = unpack_soa_experts_batch_to_dense_mlx(
                    self.up_soa, self.up_luts, self.up_alpha, self.up_cid, e_ids_mx, self.inter_size, H, 2.0, mm_dtype
                )
                g_rot = mx.gather_mm(x_sub, wg.swapaxes(-1, -2), rhs_indices=local_e_mx, sorted_indices=True)[:, 0, :].astype(mx.float32)
                u_rot = mx.gather_mm(x_sub, wu.swapaxes(-1, -2), rhs_indices=local_e_mx, sorted_indices=True)[:, 0, :].astype(mx.float32)
                del wg, wu

                mid_rot = fused_moe_rht512_swiglu_rht512(
                    g_rot, u_rot, self.basis_i_left.signs, self.basis_i_right.signs, out_dtype=mm_dtype
                )[:, None, :]
                wd = unpack_soa_experts_batch_to_dense_mlx(
                    self.down_soa, self.down_luts, self.down_alpha, self.down_cid, e_ids_mx, H, self.inter_size, 3.0, mm_dtype
                )
                d_rot = mx.gather_mm(mid_rot, wd.swapaxes(-1, -2), rhs_indices=local_e_mx, sorted_indices=True)[:, 0, :].astype(mx.float32)
                del wd

                final_rot = final_rot.at[t_idx_mx].add(d_rot * w_mx)

            sh_down_rot, s_gate = self._shared_expert_forward_rot(x_flat, x_rot)
            comb_rot = final_rot + sh_down_rot * s_gate
            return self.basis_h_left.apply_last_inv(comb_rot, out_dtype=hidden_states.dtype).reshape(B, T, H)

        # Shared expert (fallback for non-SoA Rung 0)
        shared_out = self._shared_expert_forward(x_flat, x_rot)

        # Group strictly active experts on CPU index arrays (fallback for non-SoA Rung 0)
        mx.eval(top_idx, top_val)
        idx_np = np.asarray(top_idx, dtype=np.int32)      # (N_tok, 8)
        val_np = np.asarray(top_val, dtype=np.float32)    # (N_tok, 8)

        # Map each active expert -> list of (tok_idx, weight)
        exp_toks: Dict[int, List[int]] = {}
        exp_ws: Dict[int, List[float]] = {}
        for t in range(N_tok):
            for k in range(eff_top_k):
                e = int(idx_np[t, k])
                if e not in exp_toks:
                    exp_toks[e] = []
                    exp_ws[e] = []
                exp_toks[e].append(t)
                exp_ws[e].append(float(val_np[t, k]))

        final_rot = mx.zeros((N_tok, H), dtype=mx.float32)
        for e, t_list in exp_toks.items():
            t_arr = mx.array(t_list, dtype=mx.uint32)
            w_arr = mx.array(exp_ws[e], dtype=mx.float32)[:, None]
            x_e = x_rot[t_arr]  # (c, 2048)

            g_rot = cquant_linear_rot(
                x_e,
                packed=self.gate_packed[e] if self.gate_packed is not None else None,
                soa=self.gate_soa[e] if self.gate_soa is not None else None,
                lut=self.gate_luts[self.gate_cid_list[e]],
                row_alpha=self.gate_alpha[e],
                m=self.inter_size, n=H, bpw=2.0,
            )
            u_rot = cquant_linear_rot(
                x_e,
                packed=self.up_packed[e] if self.up_packed is not None else None,
                soa=self.up_soa[e] if self.up_soa is not None else None,
                lut=self.up_luts[self.up_cid_list[e]],
                row_alpha=self.up_alpha[e],
                m=self.inter_size, n=H, bpw=2.0,
            )
            mid_rot = fused_moe_rht512_swiglu_rht512(
                g_rot, u_rot, self.basis_i_left.signs, self.basis_i_right.signs,
                out_dtype=mx.float32 if len(t_list) <= 8 else mx.bfloat16,
            )
            d_rot = cquant_linear_rot(
                mid_rot,
                packed=self.down_packed[e] if self.down_packed is not None else None,
                soa=self.down_soa[e] if self.down_soa is not None else None,
                lut=self.down_luts[self.down_cid_list[e]],
                row_alpha=self.down_alpha[e],
                m=H, n=self.inter_size, bpw=3.0,
            )
            final_rot = final_rot.at[t_arr].add(d_rot * w_arr)

        routed_out = self.basis_h_left.apply_last_inv(final_rot, out_dtype=hidden_states.dtype)
        return (routed_out + shared_out).reshape(B, T, H)


# ==============================================================================
# 7. Decoder Layer & Full 40-Layer CoastlineQwen4Model
# ==============================================================================


_ASYNC_PIPE_CUTS_CACHE: Tuple[Optional[str], Tuple[int, ...]] = (None, (0, 1, 4, 12))


def _resolve_async_pipe_cuts() -> Tuple[int, ...]:
    global _ASYNC_PIPE_CUTS_CACHE
    raw = os.environ.get("COASTLINE_QWEN4_ASYNC_CUTS")
    if raw == _ASYNC_PIPE_CUTS_CACHE[0]:
        return _ASYNC_PIPE_CUTS_CACHE[1]
    if raw is None or not raw.strip():
        parsed: Tuple[int, ...] = (0, 1, 4, 12)
    elif raw.strip().lower() in ("none", "off", "0"):
        parsed = ()
    else:
        parsed = tuple(int(p.strip()) for p in raw.split(",") if p.strip())
    _ASYNC_PIPE_CUTS_CACHE = (raw, parsed)
    return parsed


class Qwen4DecoderLayer(nn.Module):
    _supports_last_only: bool = True

    def __init__(self, config: CoastlineQwen4Config, layer_idx: int, engram_table: Optional[Qwen4Q4_0EngramTable] = None) -> None:
        super().__init__()
        self.layer_idx = int(layer_idx)
        self.is_linear = config.is_linear_layer(layer_idx)
        self.linear_attn = Qwen4GatedDeltaNet(config) if self.is_linear else None
        self.self_attn = Qwen4Attention(config) if not self.is_linear else None
        self.mlp = Qwen4SparseMoeBlock(config)
        self.ple = Qwen4PLELayer(config, engram_table=engram_table) if config.has_ple(layer_idx) else None
        self.attn_hyper_connection = Qwen4GatedResidual(config, use_combine=True)
        self.mlp_hyper_connection = Qwen4GatedResidual(config, use_combine=True)

    def supports_hc_fuse_decode(self, use_fused: bool) -> bool:
        return bool(
            use_fused
            and self.attn_hyper_connection.use_hc_fuse
            and self.mlp_hyper_connection.use_hc_fuse
            and self.attn_hyper_connection.supports_hc_v2()
            and self.mlp_hyper_connection.supports_hc_v2()
            and getattr(self.mlp, "use_megakernel_moe", False)
            and self.mlp.gate_soa is not None
            and self.mlp.shared_gate is not None
            and self.mlp.shared_gate.soa is not None
            and resolve_moe_kernel_mode() == "split_v2"
        )

    def __call__(
        self,
        hidden_states: mx.array,
        mask: Optional[Any] = None,
        layer_cache: Optional[Any] = None,
        idx_cache: Optional[Dict[str, Any]] = None,
        ple_embeddings: Optional[mx.array] = None,
        ple_cache: Optional[Dict[str, Any]] = None,
        use_fused: bool = True,
        pre_prologue: Optional[Tuple[mx.array, mx.array]] = None,
        next_hc: Optional[Qwen4GatedResidual] = None,
        *,
        capture_snapshots: bool = False,
        gdn_snap_out: Optional[Dict[str, Any]] = None,
        idx_snap_out: Optional[Dict[str, Any]] = None,
        ple_snap_out: Optional[Dict[str, Any]] = None,
        tap_out: Optional[List[mx.array]] = None,
        last_only: bool = False,
        attn_last_only: bool = False,
        pre_multi_hc: Optional[Tuple[mx.array, mx.array, Optional[mx.array]]] = None,
        next_multi_hc: Optional[Qwen4GatedResidual] = None,
        tree_plan: Optional[Any] = None,
    ):
        B, T, _ = hidden_states.shape
        is_tree = bool(tree_plan is not None and getattr(tree_plan, "is_tree", False))
        if self.ple is not None:
            assert ple_embeddings is not None
            hidden_states = self.ple(
                hidden_states,
                ple_embeddings,
                ple_cache=ple_cache,
                snap_out=ple_snap_out,
                hidden_in=hidden_states,
                tree_plan=tree_plan if is_tree else None,
            )
            pre_prologue = None
            pre_multi_hc = None

        use_hc_fuse_path = (
            B == 1
            and T == 1
            and not capture_snapshots
            and not is_tree
            and self.supports_hc_fuse_decode(use_fused)
        )
        if use_hc_fuse_path:
            if pre_prologue is not None:
                normed, normed_rot = pre_prologue
            else:
                normed, normed_rot, _ = fused_hc_prologue_8192(
                    hidden_states,
                    self.attn_hyper_connection.hc_norm.weight_plus_1,
                    self.attn_hyper_connection.basis_8192_r.signs,
                    self.attn_hyper_connection.hc_norm.eps,
                    None,
                )
            if self.is_linear:
                assert self.linear_attn is not None and self.linear_attn.out_proj is not None
                mixed, mixed_rot, hyper_in, inj_w = self.attn_hyper_connection.forward_from_prologue(
                    hidden_states, normed, normed_rot, signs_right_2048=self.linear_attn.basis_in.signs
                )
                if tap_out is not None:
                    tap_out.append(mixed)
                sub_rot = self.linear_attn(
                    mixed, cache=layer_cache, use_fused=use_fused, return_rot=True, x_rot_in=mixed_rot
                )
                out_signs_l = self.linear_attn.out_proj.basis_left.signs
            else:
                assert self.self_attn is not None and self.self_attn.o_proj is not None
                mixed, mixed_rot, hyper_in, inj_w = self.attn_hyper_connection.forward_from_prologue(
                    hidden_states, normed, normed_rot, signs_right_2048=self.self_attn.basis_in.signs
                )
                if tap_out is not None:
                    tap_out.append(mixed)
                sub_rot = self.self_attn(
                    mixed, mask=mask, cache=layer_cache, idx_cache=idx_cache,
                    use_fused=use_fused, return_rot=True, x_rot_in=mixed_rot,
                )
                out_signs_l = self.self_attn.o_proj.basis_left.signs

            hidden_states, mlp_normed, mlp_normed_rot = fused_inv_basis2048_inject_hc_prologue(
                sub_rot,
                out_signs_l,
                hyper_in,
                inj_w,
                self.mlp_hyper_connection.hc_norm.weight_plus_1,
                self.mlp_hyper_connection.basis_8192_r.signs,
                self.mlp_hyper_connection._eps_mx,
            )
            mixed, mixed_rot, hyper_in, inj_w = self.mlp_hyper_connection.forward_from_prologue(
                hidden_states, mlp_normed, mlp_normed_rot, signs_right_2048=self.mlp.basis_h_right.signs
            )
            next_pro_args = (
                (next_hc.hc_norm.weight_plus_1, next_hc.basis_8192_r.signs, next_hc._eps_mx)
                if next_hc is not None
                else None
            )
            hidden_states, aux = moe_9slot_split_v2(
                mixed, hyper_in, inj_w,
                self.mlp.router_weight, self.mlp.shared_gate_weight,
                self.mlp.basis_h_right.signs, self.mlp.basis_h_left.signs,
                self.mlp.basis_i_left.signs, self.mlp.basis_i_right.signs,
                self.mlp.shared_gate.soa, self.mlp.shared_gate.lut, self.mlp.shared_gate.row_alpha,
                self.mlp.shared_up.soa,   self.mlp.shared_up.lut,   self.mlp.shared_up.row_alpha,
                self.mlp.shared_down.soa, self.mlp.shared_down.lut, self.mlp.shared_down.row_alpha,
                self.mlp.gate_soa, self.mlp.gate_luts, self.mlp.gate_alpha, self.mlp.gate_cid,
                self.mlp.up_soa,   self.mlp.up_luts,   self.mlp.up_alpha,   self.mlp.up_cid,
                self.mlp.down_soa, self.mlp.down_luts, self.mlp.down_alpha, self.mlp.down_cid,
                x_rot_in=mixed_rot,
                next_hc_prologue=next_pro_args,
            )
            if next_hc is not None:
                return hidden_states, aux
            return hidden_states

        if pre_multi_hc is not None:
            mixed, hyper_in, inj_w = self.attn_hyper_connection.forward_from_normed_multi(
                hidden_states, pre_multi_hc[0], pre_multi_hc[1], pre_multi_hc[2], batch_shape=(B, T)
            )
        else:
            mixed, hyper_in, inj_w = self.attn_hyper_connection(hidden_states)
        if tap_out is not None:
            tap_out.append(mixed)

        can_double_inject = bool(
            not last_only
            and not attn_last_only
            and not capture_snapshots
            and not is_tree
            and 9 <= B * T <= 4096
            and qwen4_hc_prefill_fused_enabled()
            and self.attn_hyper_connection.supports_hc_multi_fused(hyper_in)
            and self.mlp_hyper_connection.supports_hc_multi_fused(hyper_in)
            and next_multi_hc is not None
            and next_multi_hc.supports_hc_multi_fused(hyper_in)
        )
        attn_sub_out: Optional[mx.array] = None
        attn_inj_w: Optional[mx.array] = None
        attn_hyper_0: Optional[mx.array] = None

        if self.attn_hyper_connection.use_fused_hc and B == 1 and T == 1 and use_fused and not capture_snapshots and not is_tree:
            if self.is_linear:
                assert self.linear_attn is not None and self.linear_attn.out_proj is not None
                sub_rot = self.linear_attn(mixed, cache=layer_cache, use_fused=use_fused, return_rot=True)
                hidden_states = fused_inv_basis2048_hc_inject(sub_rot, self.linear_attn.out_proj.basis_left.signs, hyper_in, inj_w)
            else:
                assert self.self_attn is not None and self.self_attn.o_proj is not None
                sub_rot = self.self_attn(mixed, mask=mask, cache=layer_cache, idx_cache=idx_cache, use_fused=use_fused, return_rot=True)
                hidden_states = fused_inv_basis2048_hc_inject(sub_rot, self.self_attn.o_proj.basis_left.signs, hyper_in, inj_w)
            mlp_mixed, mlp_hyper_in, mlp_inj_w = self.mlp_hyper_connection(hidden_states)
        else:
            if self.is_linear:
                assert self.linear_attn is not None
                sub_out = self.linear_attn(
                    mixed,
                    cache=layer_cache,
                    use_fused=use_fused,
                    capture_snapshots=capture_snapshots,
                    snap_out=gdn_snap_out,
                    tree_plan=tree_plan if is_tree else None,
                )
            else:
                assert self.self_attn is not None
                sub_out = self.self_attn(
                    mixed,
                    mask=mask,
                    cache=layer_cache,
                    idx_cache=idx_cache,
                    use_fused=use_fused,
                    capture_snapshots=capture_snapshots,
                    idx_snap_out=idx_snap_out,
                    last_only=attn_last_only,
                    tree_plan=tree_plan if is_tree else None,
                )
            if (last_only or attn_last_only) and T > 1:
                hyper_in = hyper_in[:, -1:, :]
                if int(sub_out.shape[1]) > 1:
                    sub_out = sub_out[:, -1:, :]
                inj_w = inj_w[:, -1:, :]
                T = 1
                can_double_inject = False

            if qwen4_slc_warm_enabled() and self.mlp.shared_gate is not None and self.mlp.shared_gate.soa is not None:
                sub_out = qwen4_slc_touch(self.mlp.shared_gate.soa, sub_out, max_kb=1024)

            if can_double_inject and int(sub_out.shape[-1]) == 2048:
                # Wave 1.5 doubleInject: skip writing intermediate 8 MiB `hidden_mid`!
                # Apply `(sub_out, inj_w)` in registers during MLP HC prologue, then combine
                # both injections + next layer's Attn HC prologue in 1 launch after MLP!
                attn_hyper_0 = hyper_in
                attn_sub_out = sub_out
                attn_inj_w = inj_w
                mlp_normed, mlp_normed_rot, mlp_inj_w = fused_hc_prologue_8192_small_b(
                    hyper_in,
                    self.mlp_hyper_connection.hc_norm.weight_plus_1,
                    self.mlp_hyper_connection.basis_8192_r.signs,
                    self.mlp_hyper_connection.hc_norm.eps,
                    self.mlp_hyper_connection.block_inject_weight if self.mlp_hyper_connection.use_combine else None,
                    rot_dtype=mx.float16,
                    pending_branch=sub_out,
                    pending_inj=inj_w,
                    write_hyper=False,
                )
                mlp_mixed, mlp_hyper_in, mlp_inj_w = self.mlp_hyper_connection.forward_from_normed_multi(
                    hyper_in, mlp_normed, mlp_normed_rot, mlp_inj_w, batch_shape=(B, T)
                )
            else:
                use_fused_inj = (
                    self.attn_hyper_connection.use_fused_hc
                    and (
                        (2 <= B * T <= 8 and qwen4_hc_small_b_enabled())
                        or (9 <= B * T <= 4096 and qwen4_hc_prefill_fused_enabled())
                    )
                    and hyper_in.dtype == mx.bfloat16
                    and int(hyper_in.shape[-1]) == 8192
                    and int(sub_out.shape[-1]) == 2048
                )
                if (
                    use_fused_inj
                    and 2 <= B * T <= 4096
                    and self.mlp_hyper_connection.supports_hc_multi_fused(hyper_in)
                ):
                    # Single launch: fuse Attn residual inject + MLP HC prologue on verify (2..8) & prefill (9..4096)!
                    hidden_states, mlp_normed, mlp_normed_rot, mlp_inj_w = fused_hc_prologue_8192_small_b(
                        hyper_in,
                        self.mlp_hyper_connection.hc_norm.weight_plus_1,
                        self.mlp_hyper_connection.basis_8192_r.signs,
                        self.mlp_hyper_connection.hc_norm.eps,
                        self.mlp_hyper_connection.block_inject_weight if self.mlp_hyper_connection.use_combine else None,
                        rot_dtype=mx.float16,
                        pending_branch=sub_out,
                        pending_inj=inj_w,
                        write_hyper=True,
                        fp32_inject_mul=verify_fp32_parity_enabled(),
                    )
                    mlp_mixed, mlp_hyper_in, mlp_inj_w = self.mlp_hyper_connection.forward_from_normed_multi(
                        hidden_states, mlp_normed, mlp_normed_rot, mlp_inj_w, batch_shape=(B, T)
                    )
                else:
                    if use_fused_inj:
                        hidden_states = fused_hc_residual_inject_8192_small_b(
                            hyper_in, sub_out, inj_w, fp32_inject_mul=verify_fp32_parity_enabled()
                        )
                    else:
                        hidden_states = hyper_in + (sub_out[:, :, None, :] * inj_w[:, :, :, None]).reshape(B, T, -1)
                    mlp_mixed, mlp_hyper_in, mlp_inj_w = self.mlp_hyper_connection(hidden_states)

        if (
            B == 1
            and T == 1
            and getattr(self.mlp, "use_megakernel_moe", False)
            and self.mlp.gate_soa is not None
            and self.mlp.shared_gate is not None
            and self.mlp.shared_gate.soa is not None
        ):
            hidden_states, _bar = moe_9slot(
                mlp_mixed, mlp_hyper_in, mlp_inj_w,
                self.mlp.router_weight, self.mlp.shared_gate_weight,
                self.mlp.basis_h_right.signs, self.mlp.basis_h_left.signs,
                self.mlp.basis_i_left.signs, self.mlp.basis_i_right.signs,
                self.mlp.shared_gate.soa, self.mlp.shared_gate.lut, self.mlp.shared_gate.row_alpha,
                self.mlp.shared_up.soa,   self.mlp.shared_up.lut,   self.mlp.shared_up.row_alpha,
                self.mlp.shared_down.soa, self.mlp.shared_down.lut, self.mlp.shared_down.row_alpha,
                self.mlp.gate_soa, self.mlp.gate_luts, self.mlp.gate_alpha, self.mlp.gate_cid,
                self.mlp.up_soa,   self.mlp.up_luts,   self.mlp.up_alpha,   self.mlp.up_cid,
                self.mlp.down_soa, self.mlp.down_luts, self.mlp.down_alpha, self.mlp.down_cid,
            )
            if next_multi_hc is not None:
                return hidden_states, None
            return hidden_states

        if (
            not can_double_inject
            and self.mlp_hyper_connection.use_fused_hc
            and 2 <= B * T <= 16
            and mlp_hyper_in.dtype == mx.bfloat16
            and hasattr(self.mlp, "supports_small_b_fused_hc_inject")
            and self.mlp.supports_small_b_fused_hc_inject(mlp_mixed, mlp_hyper_in)
        ):
            hidden_states = self.mlp.forward_small_b_with_hc_inject(mlp_mixed, mlp_hyper_in, mlp_inj_w)
            if next_multi_hc is not None:
                return hidden_states, None
            return hidden_states

        sub_out = self.mlp(mlp_mixed)
        if can_double_inject and next_multi_hc is not None and attn_hyper_0 is not None and attn_sub_out is not None and attn_inj_w is not None:
            blk_inj_w = next_multi_hc.block_inject_weight if next_multi_hc.use_combine else None
            di_res = fused_hc_double_inject_prologue_8192(
                attn_hyper_0,
                attn_sub_out,
                attn_inj_w,
                sub_out,
                mlp_inj_w,
                next_multi_hc.hc_norm.weight_plus_1,
                next_multi_hc.basis_8192_r.signs,
                eps=next_multi_hc.hc_norm.eps,
                out_fp16=True,
                block_inject_w=blk_inj_w,
            )
            if blk_inj_w is not None:
                hidden_states, next_n, next_nr, next_iw = di_res
                return hidden_states, (next_n, next_nr, next_iw)
            hidden_states, next_n, next_nr = di_res
            return hidden_states, (next_n, next_nr, None)

        if self.mlp_hyper_connection.use_fused_hc and B == 1 and T == 1:
            hidden_states = fused_hc_residual_inject_8192(mlp_hyper_in, sub_out, mlp_inj_w)
        elif (
            self.mlp_hyper_connection.use_fused_hc
            and (
                (2 <= B * T <= 8 and qwen4_hc_small_b_enabled())
                or (9 <= B * T <= 4096 and qwen4_hc_prefill_fused_enabled())
            )
            and mlp_hyper_in.dtype == mx.bfloat16
            and int(mlp_hyper_in.shape[-1]) == 8192
            and int(sub_out.shape[-1]) == 2048
        ):
            hidden_states = fused_hc_residual_inject_8192_small_b(
                mlp_hyper_in, sub_out, mlp_inj_w, fp32_inject_mul=verify_fp32_parity_enabled()
            )
        else:
            hidden_states = mlp_hyper_in + (sub_out[:, :, None, :] * mlp_inj_w[:, :, :, None]).reshape(B, T, -1)
        if next_multi_hc is not None:
            return hidden_states, None
        return hidden_states


class CoastlineQwen4Cache:
    """Hybrid cache for Qwen4-35B-A3B: 30 GDN ArraysCaches + 10 QSA KVCaches/TQ4KVCaches + 10 Indexer caches + Layer-2 PLE cache."""

    def __init__(self, config: CoastlineQwen4Config, *, kv_quant: str = "bf16") -> None:
        self.config = config
        qmode = resolve_kv_quant(kv_quant)
        self.kv_quant = qmode
        self.layer_caches: List[Any] = [
            ArraysCache(size=2)
            if config.is_linear_layer(i)
            else (TQ4KVCache() if qmode == "tq4" else KVCache())
            for i in range(config.num_hidden_layers)
        ]
        self.idx_caches: Dict[int, Dict[str, Any]] = {
            i: {} for i in range(config.num_hidden_layers) if not config.is_linear_layer(i)
        }
        self.ple_cache: Dict[str, Any] = {}
        self._verify_gdn_snaps: Dict[int, Dict[str, Any]] = {}
        self._verify_idx_snaps: Dict[int, Dict[str, Any]] = {}
        self._verify_ple_snap: Dict[str, Any] = {}

    def __iter__(self):
        return iter(self.layer_caches)

    def __len__(self) -> int:
        return len(self.layer_caches)

    def __getitem__(self, idx: int) -> Any:
        return self.layer_caches[idx]

    @property
    def offset(self) -> int:
        for c in self.layer_caches:
            if isinstance(c, (KVCache, TQ4KVCache)):
                return int(c.offset)
        return 0

    def clear_verify_snapshots(self) -> None:
        """Release transient per-step speculative verification snapshots immediately."""
        self._verify_gdn_snaps.clear()
        self._verify_idx_snaps.clear()
        self._verify_ple_snap.clear()

    def flush_deferred(self) -> int:
        """Materialize any deferred in-register GDN rollback tuples back into layer caches."""
        return flush_qwen4_cache_deferred(self)

    def rollback(
        self,
        keep: int,
        verify_len: int,
        *,
        commit_indices: Optional[Sequence[int]] = None,
    ) -> None:
        """Exact O(1) rollback after a linear or tree speculative verify, keeping `keep` tokens."""
        keep = int(keep)
        verify_len = int(verify_len)
        if keep < 0 or keep > verify_len:
            raise ValueError(f"Invalid rollback keep={keep} for verify_len={verify_len}")
        is_tree_snap = (
            commit_indices is not None
            or any(s.get("is_tree") for s in self._verify_gdn_snaps.values())
            or any(s.get("is_tree") for s in self._verify_idx_snaps.values())
            or bool(self._verify_ple_snap.get("is_tree"))
        )
        try:
            if is_tree_snap:
                c_idx = (
                    [int(x) for x in commit_indices]
                    if commit_indices is not None
                    else list(range(keep))
                )
                if len(c_idx) != keep:
                    raise ValueError(
                        f"commit_indices length ({len(c_idx)}) != keep ({keep})"
                    )
                for pos_i, idx in enumerate(c_idx):
                    if idx < 0 or idx >= verify_len:
                        raise ValueError(
                            f"commit_indices[{pos_i}]={idx} out of range [0, {verify_len})"
                        )
                    if pos_i > 0 and idx <= c_idx[pos_i - 1]:
                        raise ValueError(
                            f"commit_indices must be strictly ascending, got {c_idx}"
                        )
                is_linear_cidx = c_idx == list(range(keep))
                c_idx_mx = mx.array(c_idx, dtype=mx.int32) if (keep > 0 and not is_linear_cidx) else None

                for i, c in enumerate(self.layer_caches):
                    if isinstance(c, TQ4KVCache):
                        past_len = int(c.offset) - verify_len
                        c.compact_commit(past_len, c_idx, verify_len)
                    elif isinstance(c, KVCache):
                        past_len = int(c.offset) - verify_len
                        if keep == 0:
                            c.trim(verify_len)
                        else:
                            assert c.keys is not None and c.values is not None
                            c.keys, c.values = qwen4_qsa_compact_kv_rows(
                                c.keys, c.values, past_len, c_idx
                            )
                            c.offset = past_len + keep
                    else:
                        snap = self._verify_gdn_snaps.get(i)
                        if snap is None:
                            raise RuntimeError(
                                f"Missing GDN verification snapshot for layer {i} during tree rollback({keep}, {verify_len})."
                            )
                        n_keep = int(self.config.linear_conv_kernel_dim) - 1
                        prev_conv, mqkv = snap["conv_pair"]
                        if keep == 0:
                            c[0] = prev_conv
                        else:
                            kept_mqkv = (
                                mqkv[:, :keep, :]
                                if is_linear_cidx
                                else mqkv[:, c_idx_mx, :]
                            )
                            if keep >= n_keep:
                                c[0] = mx.contiguous(kept_mqkv[:, -n_keep:, :])
                            else:
                                c[0] = mx.concatenate(
                                    [prev_conv[:, keep:, :], kept_mqkv], axis=1
                                )
                        qwen4_gdn_rollback_layer(
                            c, snap, keep, verify_len, commit_indices=c_idx
                        )

                for i, d in self.idx_caches.items():
                    isnap = self._verify_idx_snaps.get(i)
                    if isnap is None:
                        raise RuntimeError(
                            f"Missing QSA indexer snapshot for layer {i} during tree rollback({keep}, {verify_len})."
                        )
                    if isnap.get("is_tree"):
                        d["n_pooled"] = int(isnap["base_pooled"])
                        if d["n_pooled"] == 0:
                            d.pop("pooled_keys", None)
                        d["partial_keys"] = isnap.get("prev_partial")
                        prev_pend = list(isnap.get("prev_pending") or ())
                        if keep > 0:
                            raw_k = isnap["tree_raw_k"]
                            kept_raw_k = (
                                raw_k[:, :keep, :]
                                if is_linear_cidx
                                else raw_k[:, c_idx_mx, :]
                            )
                            d["pending_chunks"] = prev_pend + [mx.contiguous(kept_raw_k)]
                        else:
                            d["pending_chunks"] = prev_pend
                    else:
                        compress = int(isnap["compress"])
                        new_off = int(isnap["prev_offset"]) + keep
                        new_n_pooled = new_off // compress
                        rem = new_off - new_n_pooled * compress
                        s0 = (new_n_pooled - int(isnap["base_pooled"])) * compress
                        raw_tail = isnap["raw_tail"]
                        d["n_pooled"] = new_n_pooled
                        d["pending_chunks"] = []
                        if new_n_pooled == 0:
                            d.pop("pooled_keys", None)
                        d["partial_keys"] = (
                            mx.contiguous(raw_tail[:, s0 : s0 + rem, :]) if rem > 0 else None
                        )

                if self._verify_ple_snap:
                    if "tree_prev_ctx" in self._verify_ple_snap and "tree_tokens" in self._verify_ple_snap:
                        ctx_len = int(self.config.ngram_size) - 1
                        prev_ctx = self._verify_ple_snap["tree_prev_ctx"]
                        tree_toks = self._verify_ple_snap["tree_tokens"]
                        if keep > 0:
                            kept_toks = tree_toks[:, c_idx]
                            full_ctx = np.concatenate([prev_ctx, kept_toks], axis=-1)
                            ctx = full_ctx[:, -ctx_len:].copy()
                        else:
                            ctx = prev_ctx.copy()
                        self.ple_cache["ngram_ctx"] = ctx
                        self.ple_cache["ngram_ctx_mx"] = mx.array(ctx, dtype=mx.int64)
                        self.ple_cache["ngram_ctx_gpu_dirty"] = False
                    if "tree_gated_normed" in self._verify_ple_snap:
                        short_len = (int(self.config.ple_conv_kernel_size) - 1) * int(self.config.ngram_size)
                        self.ple_cache["conv_state"] = reconstruct_ple_conv_state_tree(
                            self._verify_ple_snap.get("tree_prev_conv"),
                            self._verify_ple_snap["tree_gated_normed"],
                            c_idx,
                            state_len=short_len,
                        )
            elif keep < verify_len:
                trim_n = verify_len - keep
                for i, c in enumerate(self.layer_caches):
                    if isinstance(c, (KVCache, TQ4KVCache)):
                        c.trim(trim_n)
                    else:
                        snap = self._verify_gdn_snaps.get(i)
                        if snap is None:
                            raise RuntimeError(
                                f"Missing GDN verification snapshot for layer {i} during rollback({keep}, {verify_len})."
                            )
                        conv_hist = snap.get("conv_history")
                        n_keep = int(self.config.linear_conv_kernel_dim) - 1
                        if conv_hist is not None:
                            c[0] = mx.contiguous(conv_hist[:, keep : keep + n_keep, :])
                        else:
                            prev_conv, mqkv = snap["conv_pair"]
                            if keep == 0:
                                c[0] = prev_conv
                            elif keep >= n_keep:
                                c[0] = mx.contiguous(mqkv[:, keep - n_keep : keep, :])
                            else:
                                c[0] = mx.concatenate([prev_conv[:, keep:, :], mqkv[:, :keep, :]], axis=1)
                        qwen4_gdn_rollback_layer(c, snap, keep, verify_len)

                for i, d in self.idx_caches.items():
                    isnap = self._verify_idx_snaps.get(i)
                    if isnap is None:
                        raise RuntimeError(
                            f"Missing QSA indexer snapshot for layer {i} during rollback({keep}, {verify_len})."
                        )
                    compress = int(isnap["compress"])
                    new_off = int(isnap["prev_offset"]) + keep
                    new_n_pooled = new_off // compress
                    rem = new_off - new_n_pooled * compress
                    s0 = (new_n_pooled - int(isnap["base_pooled"])) * compress
                    raw_tail = isnap["raw_tail"]
                    d["n_pooled"] = new_n_pooled
                    d["pending_chunks"] = []
                    if new_n_pooled == 0:
                        d.pop("pooled_keys", None)
                    d["partial_keys"] = mx.contiguous(raw_tail[:, s0 : s0 + rem, :]) if rem > 0 else None

                if self._verify_ple_snap:
                    ng_hist = self._verify_ple_snap.get("ngram_history")
                    if ng_hist is not None:
                        ctx_len = int(self.config.ngram_size) - 1
                        if isinstance(ng_hist, mx.array):
                            ctx_mx = mx.contiguous(ng_hist[:, keep : keep + ctx_len].astype(mx.int64))
                            self.ple_cache["ngram_ctx_mx"] = ctx_mx
                            self.ple_cache["ngram_ctx_gpu_dirty"] = True
                        else:
                            ctx = ng_hist[:, keep : keep + ctx_len].copy()
                            self.ple_cache["ngram_ctx"] = ctx
                            self.ple_cache["ngram_ctx_mx"] = mx.array(ctx, dtype=mx.int64)
                            self.ple_cache["ngram_ctx_gpu_dirty"] = False
                    conv_hist = self._verify_ple_snap.get("conv_history")
                    if conv_hist is not None:
                        short_len = (int(self.config.ple_conv_kernel_size) - 1) * 3
                        self.ple_cache["conv_state"] = mx.contiguous(conv_hist[:, keep : keep + short_len, :])
            else:
                for i, c in enumerate(self.layer_caches):
                    if not isinstance(c, (KVCache, TQ4KVCache)):
                        snap = self._verify_gdn_snaps.get(i)
                        if snap is not None and snap.get("state_written") is False:
                            qwen4_gdn_rollback_layer(c, snap, keep, verify_len)
        finally:
            self.clear_verify_snapshots()


class CoastlineQwen4Model(nn.Module):
    """Full 40-layer Coastline Qwen4-35B-A3B 2.41-bit MLX Model."""

    _supports_tail_absorb_last_only = True
    _supports_forward_hidden_last_only = True
    _supports_input_ids_np = True
    _supports_spec_tree = True

    def __init__(
        self,
        config: CoastlineQwen4Config,
        engram_table: Optional[Qwen4Q4_0EngramTable] = None,
        *,
        kv_quant: str = "bf16",
    ) -> None:
        super().__init__()
        self.config = config
        self.engram_table = engram_table
        self.kv_quant = resolve_kv_quant(kv_quant)
        self.embed_tokens: Optional[Qwen4QuantEmbedding] = None
        self.layers = [Qwen4DecoderLayer(config, i, engram_table=engram_table) for i in range(config.num_hidden_layers)]
        self.hyper_connection_mixer = Qwen4GatedResidual(config, use_combine=False)
        self.lm_head: Optional[Qwen4QuantLMHead] = None
        self.use_fused = True
        self._engram_exec: Optional[ThreadPoolExecutor] = (
            ThreadPoolExecutor(max_workers=1, thread_name_prefix="qwen4_engram_async")
            if (engram_table is not None and engram_table.mode != "metal_nocopy")
            else None
        )

    def _get_engram_exec(self) -> ThreadPoolExecutor:
        if self._engram_exec is None:
            self._engram_exec = ThreadPoolExecutor(
                max_workers=1, thread_name_prefix="qwen4_engram_async"
            )
        return self._engram_exec

    def close(self) -> None:
        ex = getattr(self, "_engram_exec", None)
        if ex is not None:
            self._engram_exec = None
            try:
                ex.shutdown(wait=True)
            except Exception:
                pass
        if self.engram_table is not None:
            self.engram_table.close()

    def __del__(self) -> None:
        ex = getattr(self, "_engram_exec", None)
        if ex is not None:
            self._engram_exec = None
            try:
                ex.shutdown(wait=False)
            except Exception:
                pass

    def make_cache(self, *, kv_quant: Optional[str] = None) -> CoastlineQwen4Cache:
        return CoastlineQwen4Cache(self.config, kv_quant=self.kv_quant if kv_quant is None else kv_quant)

    def _ple_layer(self) -> Optional[Qwen4PLELayer]:
        for lyr in self.layers:
            if lyr.ple is not None:
                return lyr.ple
        return None

    def _first_ple_layer_info(self) -> Tuple[Optional[int], Optional[Qwen4PLELayer]]:
        for idx, lyr in enumerate(self.layers):
            if lyr.ple is not None:
                return idx, lyr.ple
        return None, None

    def forward_hidden(
        self,
        input_ids: mx.array,
        cache: Optional[CoastlineQwen4Cache] = None,
        *,
        variant: str = "auto",
        input_ids_np: Optional[np.ndarray] = None,
        tap_layers: Optional[Sequence[int]] = None,
        tap_mode: str = "post_next_hc_mix",
        capture_snapshots: bool = False,
        last_only: bool = False,
        tree_plan: Optional[Any] = None,
    ) -> Union[mx.array, Tuple[mx.array, mx.array]]:
        del variant
        assert self.embed_tokens is not None
        B, T = input_ids.shape
        is_tree = bool(tree_plan is not None and getattr(tree_plan, "is_tree", False))
        tap_order = [int(x) for x in tap_layers] if tap_layers else []
        tap_set = set(tap_order)
        if tap_order and tap_mode not in ("post_next_hc_mix", "layer_output_mean"):
            raise ValueError(f"Unsupported tap_mode={tap_mode!r}")
        captured_taps: Dict[int, mx.array] = {}

        if cache is not None:
            cache.clear_verify_snapshots()

        # Standard causal mask for QSA layers (for T=1 this is None; compute early without touching ple)
        attn_cache_ref = None
        if cache is not None:
            for c in cache.layer_caches:
                if isinstance(c, (KVCache, TQ4KVCache)):
                    attn_cache_ref = c
                    break

        async_pipe_raw = os.environ.get("COASTLINE_QWEN4_ASYNC_PIPE")
        async_pipe_explicit_off = (
            async_pipe_raw is not None
            and async_pipe_raw.strip().lower() in ("0", "false", "no", "off")
        )
        async_batch_on = _resolve_engram_async_batch()
        if (
            is_tree
            or async_pipe_explicit_off
            or self.engram_table is None
            or self.engram_table.mode == "metal_nocopy"
            or B != 1
        ):
            async_pipe = False
        elif async_batch_on:
            # Overlap Engram CPU/NVMe gather with pre-PLE layers for ALL B=1, 1<=T<=8 steps
            # (including DFlash2 B=2..8 verify with capture_snapshots=True and input_ids_np!).
            async_pipe = 1 <= T <= 8
        else:
            # Legacy A/B mode (`COASTLINE_ENGRAM_ASYNC_BATCH=0`): restrict async overlap to T==1 only.
            async_pipe = (
                resolve_qwen4_opt_flag("COASTLINE_QWEN4_ASYNC_PIPE")
                and T == 1
                and not capture_snapshots
            )

        first_ple_idx, ple_lyr = self._first_ple_layer_info()
        ple_snap_dict = cache._verify_ple_snap if (capture_snapshots and cache is not None) else None

        def _finalize_output(h_out: mx.array) -> Union[mx.array, Tuple[mx.array, mx.array]]:
            if not tap_order:
                return h_out
            last_idx = len(self.layers) - 1
            if tap_mode == "post_next_hc_mix" and last_idx in tap_set and last_idx not in captured_taps:
                captured_taps[last_idx] = h_out
            taps = mx.concatenate([captured_taps[k] for k in tap_order], axis=-1)
            return h_out, taps

        if async_pipe and ple_lyr is not None and first_ple_idx is not None and first_ple_idx >= 1:
            # Validate cuts BEFORE mutating pre-PLE layers or PLE history so bad env values fail cleanly.
            async_cuts = _resolve_async_pipe_cuts()
            n_layers = len(self.layers)

            # Snapshot pre-PLE layer caches & PLE n-gram history for atomic rollback on Engram I/O error.
            pre_layer_snaps: List[Tuple[int, Any, Any]] = []
            if cache is not None:
                for _pi in range(first_ple_idx):
                    _lc = cache.layer_caches[_pi]
                    _ls: Any = None
                    if isinstance(_lc, ArraysCache):
                        _c_raw = list(getattr(_lc, "_cache_list", _lc.cache))
                        _ls = (_c_raw, _lc.left_padding, _lc.lengths, getattr(_lc, "_pending_replay", None))
                    elif isinstance(_lc, KVCache):
                        _ls = (_lc.keys, _lc.values, int(_lc.offset))
                    elif isinstance(_lc, TQ4KVCache):
                        _ls = int(_lc.offset)
                    _ic = cache.idx_caches.get(_pi)
                    _is = dict(_ic) if isinstance(_ic, dict) else None
                    if (
                        isinstance(_is, dict)
                        and "pending_chunks" in _is
                        and isinstance(_is["pending_chunks"], list)
                    ):
                        _is["pending_chunks"] = list(_is["pending_chunks"])
                    pre_layer_snaps.append((_pi, _ls, _is))
            ple_c = cache.ple_cache if cache is not None else None
            ple_snap = (
                (
                    ple_c.get("ngram_ctx").copy() if ple_c.get("ngram_ctx") is not None else None,
                    ple_c.get("ngram_ctx_mx"),
                    ple_c.get("ngram_ctx_gpu_dirty", False),
                )
                if ple_c is not None
                else None
            )

            # Eager submit launches Engram CPU/NVMe gather on `_engram_exec` BEFORE Embed + pre-PLE layers
            # when `input_ids_np` is supplied or `T > 1` or `capture_snapshots=True`.
            # For lazy T==1 without `input_ids_np`, queue Embed + pre-PLE layers + `mx.async_eval` FIRST
            # so a pending upstream GPU argmax doesn't stall Layer-0 submission!
            eager_launch = (input_ids_np is not None) or (T > 1) or capture_snapshots
            engram_future: Optional[Future] = None
            pre_pro: Optional[Tuple[mx.array, mx.array]] = None
            try:
                if eager_launch:
                    ids_np = (
                        np.asarray(input_ids_np, dtype=np.int64).reshape(B, T)
                        if input_ids_np is not None
                        else np.asarray(input_ids, dtype=np.int64).reshape(B, T)
                    )
                    # Deterministic main-thread ngram_ctx update & verify snapshot BEFORE async I/O.
                    ngram_ids = ple_lyr.compute_ngram_ids(ids_np, ple_c, snap_out=ple_snap_dict)
                    engram_future = self._get_engram_exec().submit(
                        self.engram_table._gather_bf16_u16_np, ngram_ids
                    )

                # 1. Queue Embed + pre-PLE layers (0 .. first_ple_idx - 1) on Metal GPU immediately!
                h = mx.tile(self.embed_tokens(input_ids), (1, 1, self.config.hc_count))
                mask = create_attention_mask(h, attn_cache_ref)
                for i in range(first_ple_idx):
                    layer = self.layers[i]
                    next_hc = None
                    if (
                        B == 1
                        and T == 1
                        and not capture_snapshots
                        and layer.supports_hc_fuse_decode(self.use_fused)
                    ):
                        cand_hc = (
                            self.layers[i + 1].attn_hyper_connection
                            if (i + 1 < n_layers and self.layers[i + 1].ple is None)
                            else None
                        )
                        if cand_hc is not None and cand_hc.use_hc_fuse and cand_hc.supports_hc_v2():
                            next_hc = cand_hc
                    tap_box: Optional[List[mx.array]] = (
                        []
                        if (tap_order and tap_mode == "post_next_hc_mix" and i > 0 and (i - 1) in tap_set)
                        else None
                    )
                    gdn_snap_dict: Optional[Dict[str, Any]] = None
                    idx_snap_dict: Optional[Dict[str, Any]] = None
                    if capture_snapshots and cache is not None:
                        if layer.is_linear:
                            gdn_snap_dict = {}
                            cache._verify_gdn_snaps[i] = gdn_snap_dict
                        else:
                            idx_snap_dict = {}
                            cache._verify_idx_snaps[i] = idx_snap_dict
                    res = layer(
                        h,
                        mask=mask,
                        layer_cache=cache.layer_caches[i] if cache is not None else None,
                        idx_cache=cache.idx_caches.get(i) if cache is not None else None,
                        ple_embeddings=None,
                        ple_cache=None,
                        use_fused=self.use_fused,
                        pre_prologue=pre_pro,
                        next_hc=next_hc,
                        capture_snapshots=capture_snapshots,
                        gdn_snap_out=gdn_snap_dict,
                        idx_snap_out=idx_snap_dict,
                        ple_snap_out=None,
                        tap_out=tap_box,
                    )
                    if next_hc is not None:
                        h, pre_pro = res
                    else:
                        h, pre_pro = res, None
                    if tap_box:
                        captured_taps[i - 1] = tap_box[0]
                    if tap_order and tap_mode == "layer_output_mean" and i in tap_set:
                        captured_taps[i] = mx.mean(
                            h.reshape(B, T, self.config.hc_count, self.config.hidden_size), axis=2
                        )
                    if i in async_cuts and i < first_ple_idx - 1:
                        if pre_pro is not None:
                            mx.async_eval(h, pre_pro[0], pre_pro[1])
                        else:
                            mx.async_eval(h)
                if pre_pro is not None:
                    mx.async_eval(h, pre_pro[0], pre_pro[1])
                else:
                    mx.async_eval(h)

                # 2. Join background Engram gather (or run concurrently while GPU executes Layer 0).
                if engram_future is not None:
                    y_bf16_u16 = engram_future.result()
                    ple_embeddings = mx.array(y_bf16_u16).view(mx.bfloat16)
                else:
                    ids_np = np.array([[int(input_ids.item())]], dtype=np.int64)
                    ngram_ids = ple_lyr.compute_ngram_ids(ids_np, ple_c, snap_out=ple_snap_dict)
                    ple_embeddings = self.engram_table.gather(ngram_ids)
            except Exception:
                if engram_future is not None:
                    engram_future.cancel()
                if cache is not None:
                    for _pi, _ls, _is in pre_layer_snaps:
                        _lc = cache.layer_caches[_pi]
                        if _ls is not None:
                            if isinstance(_lc, ArraysCache):
                                _lc.state = (list(_ls[0]), _ls[1], _ls[2])
                                if hasattr(_lc, "_pending_replay"):
                                    _lc._pending_replay = _ls[3]
                            elif isinstance(_lc, KVCache):
                                _lc.keys, _lc.values, _lc.offset = _ls
                            elif isinstance(_lc, TQ4KVCache):
                                _lc.trim(max(0, int(_lc.offset) - int(_ls)))
                        if _is is not None and _pi in cache.idx_caches:
                            cache.idx_caches[_pi].clear()
                            cache.idx_caches[_pi].update(_is)
                    cache.clear_verify_snapshots()
                if ple_c is not None and ple_snap is not None:
                    if ple_snap[0] is None:
                        ple_c.pop("ngram_ctx", None)
                    else:
                        ple_c["ngram_ctx"] = ple_snap[0]
                    if ple_snap[1] is None:
                        ple_c.pop("ngram_ctx_mx", None)
                    else:
                        ple_c["ngram_ctx_mx"] = ple_snap[1]
                    ple_c["ngram_ctx_gpu_dirty"] = ple_snap[2]
                raise

            # 3. Run remaining layers (first_ple_idx .. n_layers - 1), flushing early cuts asynchronously.
            for i in range(first_ple_idx, n_layers):
                layer = self.layers[i]
                next_hc = None
                if (
                    B == 1
                    and T == 1
                    and not capture_snapshots
                    and layer.supports_hc_fuse_decode(self.use_fused)
                ):
                    cand_hc = (
                        self.layers[i + 1].attn_hyper_connection
                        if (i + 1 < n_layers and self.layers[i + 1].ple is None)
                        else (self.hyper_connection_mixer if i + 1 == n_layers else None)
                    )
                    if cand_hc is not None and cand_hc.use_hc_fuse and cand_hc.supports_hc_v2():
                        next_hc = cand_hc
                tap_box = (
                    [] if (tap_order and tap_mode == "post_next_hc_mix" and (i - 1) in tap_set) else None
                )
                gdn_snap_dict = None
                idx_snap_dict = None
                if capture_snapshots and cache is not None:
                    if layer.is_linear:
                        gdn_snap_dict = {}
                        cache._verify_gdn_snaps[i] = gdn_snap_dict
                    else:
                        idx_snap_dict = {}
                        cache._verify_idx_snaps[i] = idx_snap_dict
                res = layer(
                    h,
                    mask=mask,
                    layer_cache=cache.layer_caches[i] if cache is not None else None,
                    idx_cache=cache.idx_caches.get(i) if cache is not None else None,
                    ple_embeddings=ple_embeddings if layer.ple is not None else None,
                    ple_cache=cache.ple_cache if (cache is not None and layer.ple is not None) else None,
                    use_fused=self.use_fused,
                    pre_prologue=pre_pro,
                    next_hc=next_hc,
                    capture_snapshots=capture_snapshots,
                    gdn_snap_out=gdn_snap_dict,
                    idx_snap_out=idx_snap_dict,
                    ple_snap_out=ple_snap_dict if layer.ple is not None else None,
                    tap_out=tap_box,
                )
                if next_hc is not None:
                    h, pre_pro = res
                else:
                    h, pre_pro = res, None
                if tap_box:
                    captured_taps[i - 1] = tap_box[0]
                if tap_order and tap_mode == "layer_output_mean" and i in tap_set:
                    captured_taps[i] = mx.mean(h.reshape(B, T, self.config.hc_count, self.config.hidden_size), axis=2)
                if i in async_cuts:
                    if pre_pro is not None:
                        mx.async_eval(h, pre_pro[0], pre_pro[1])
                    else:
                        mx.async_eval(h)
            if pre_pro is not None:
                h_out = self.hyper_connection_mixer.forward_from_prologue(h, pre_pro[0], pre_pro[1])
            else:
                h_out = self.hyper_connection_mixer(h)
            return _finalize_output(h_out)

        # Pre-Layer-0 Engram gather (zero mid-network sync!)
        ple_embeddings: Optional[mx.array] = None
        if ple_lyr is not None and self.engram_table is not None:
            if is_tree:
                ple_c = cache.ple_cache if cache is not None else None
                ids_np = input_ids_np if input_ids_np is not None else np.asarray(input_ids, dtype=np.int64)
                ngram_ids = ple_lyr.compute_ngram_ids_tree(
                    ids_np, tree_plan.parents, ple_c, snap_out=ple_snap_dict
                )
                ple_embeddings = self.engram_table.gather(ngram_ids)
            elif (
                self.engram_table.mode == "metal_nocopy"
                and self.engram_table.q_packed_mx is not None
                and self.engram_table.scales_mx is not None
                and gpu_ngram_all_t_enabled()
                and ple_lyr.layer_multipliers_mx is not None
                and ple_lyr.vocab_sizes_mx is not None
                and ple_lyr.offsets_mx is not None
                and can_use_ngram_ids_gpu_all_t(
                    input_ids,
                    ngram_size=ple_lyr.ngram_size,
                    heads_per_ngram=ple_lyr.heads_per_ngram,
                )
            ):
                ple_c = cache.ple_cache if cache is not None else None
                prev_ctx_mx: Optional[mx.array] = None
                if ple_c is not None:
                    if ple_c.get("ngram_ctx_mx") is not None:
                        prev_ctx_mx = ple_c["ngram_ctx_mx"]
                    elif ple_c.get("ngram_ctx") is not None:
                        prev_ctx_mx = mx.array(ple_c["ngram_ctx"], dtype=mx.int64)
                want_hist = ple_snap_dict is not None
                ng_res = fused_ngram_ids_gpu_all_t(
                    input_ids,
                    prev_ctx_mx,
                    ple_lyr.layer_multipliers_mx,
                    ple_lyr.vocab_sizes_mx,
                    ple_lyr.offsets_mx,
                    ple_lyr.eos_id,
                    ngram_size=ple_lyr.ngram_size,
                    heads_per_ngram=ple_lyr.heads_per_ngram,
                    out_dtype=mx.uint32,
                    return_history=want_hist,
                )
                if want_hist:
                    ng_gpu, new_ctx_mx, ng_hist_mx = ng_res
                    assert ple_snap_dict is not None
                    ple_snap_dict["ngram_history"] = ng_hist_mx
                else:
                    ng_gpu, new_ctx_mx = ng_res
                if ple_c is not None:
                    ple_c["ngram_ctx_mx"] = new_ctx_mx
                    ple_c["ngram_ctx_gpu_dirty"] = True
                ple_embeddings = q4_0_engram_gather_mlx(
                    self.engram_table.q_packed_mx,
                    self.engram_table.scales_mx,
                    ng_gpu.reshape(-1),
                    out_dtype=mx.bfloat16,
                ).reshape(B, T, -1)
            elif (
                self.engram_table.mode == "metal_nocopy"
                and not capture_snapshots
                and B == 1
                and T == 1
                and input_ids_np is None
                and self.engram_table.q_packed_mx is not None
                and self.engram_table.scales_mx is not None
            ):
                ng_gpu = ple_lyr.compute_ngram_ids_gpu_t1(input_ids, cache.ple_cache if cache is not None else None)
                ple_embeddings = q4_0_engram_gather_mlx(
                    self.engram_table.q_packed_mx, self.engram_table.scales_mx, ng_gpu, out_dtype=mx.bfloat16
                ).reshape(1, 1, 2048)
            else:
                ple_c = cache.ple_cache if cache is not None else None
                ple_snap = (
                    (
                        ple_c.get("ngram_ctx").copy() if ple_c.get("ngram_ctx") is not None else None,
                        ple_c.get("ngram_ctx_mx"),
                        ple_c.get("ngram_ctx_gpu_dirty", False),
                    )
                    if ple_c is not None
                    else None
                )
                try:
                    ids_np = input_ids_np if input_ids_np is not None else np.asarray(input_ids, dtype=np.int64)
                    ngram_ids = ple_lyr.compute_ngram_ids(ids_np, ple_c, snap_out=ple_snap_dict)
                    ple_embeddings = self.engram_table.gather(ngram_ids)
                except Exception:
                    if ple_c is not None and ple_snap is not None:
                        if ple_snap[0] is None:
                            ple_c.pop("ngram_ctx", None)
                        else:
                            ple_c["ngram_ctx"] = ple_snap[0]
                        if ple_snap[1] is None:
                            ple_c.pop("ngram_ctx_mx", None)
                        else:
                            ple_c["ngram_ctx_mx"] = ple_snap[1]
                        ple_c["ngram_ctx_gpu_dirty"] = ple_snap[2]
                    raise

        h = self.embed_tokens(input_ids)  # (B, T, 2048) BF16
        # Broadcast to 4 HyperConnection streams -> (B, T, 8192)
        h = mx.tile(h, (1, 1, self.config.hc_count))

        mask = create_attention_mask(h, attn_cache_ref)

        n_layers = len(self.layers)
        narrow_last = bool(
            last_only
            and not is_tree
            and T >= 32
            and tail_narrow_enabled()
            and (n_layers - 1) not in tap_set
        )
        attn_narrow_last = bool(
            last_only
            and not is_tree
            and T >= 32
            and (n_layers - 1) not in tap_set
            and qwen4_attn_last_only_enabled(self.config.hidden_size, self.config.head_dim)
        )
        pre_pro: Optional[Tuple[mx.array, mx.array]] = None
        pre_multi_hc: Optional[Tuple[mx.array, mx.array, Optional[mx.array]]] = None
        _ws_bytes = get_metal_working_set_bytes()
        _tight_ws = (get_host_memory_gib() < 20.0) or (0 < _ws_bytes < 20 * (1024 ** 3))
        eval_per_layer = (B * T >= (256 if _tight_ws else 512)) and (
            _qwen4_gpu_moe_prefill_enabled() or qwen4_fused_moe_mma_enabled()
        )
        prefill_async_window = resolve_qwen4_prefill_async_window() if eval_per_layer else 0
        decode_async_cuts: Tuple[int, ...] = (
            _resolve_async_pipe_cuts()
            if (B == 1 and 1 <= T <= 8 and not eval_per_layer and not async_pipe_explicit_off)
            else ()
        )
        pending_layer_evals: "deque[List[Any]]" = deque()
        for i, layer in enumerate(self.layers):
            next_hc = None
            if (
                B == 1
                and T == 1
                and not capture_snapshots
                and not is_tree
                and layer.supports_hc_fuse_decode(self.use_fused)
            ):
                cand_hc = (
                    self.layers[i + 1].attn_hyper_connection
                    if (i + 1 < n_layers and self.layers[i + 1].ple is None)
                    else (self.hyper_connection_mixer if i + 1 == n_layers else None)
                )
                if cand_hc is not None and cand_hc.use_hc_fuse and cand_hc.supports_hc_v2():
                    next_hc = cand_hc
            next_multi_hc: Optional[Qwen4GatedResidual] = None
            is_last_layer = i == n_layers - 1
            attn_hc = getattr(layer, "attn_hyper_connection", None)
            mlp_hc = getattr(layer, "mlp_hyper_connection", None)
            if (
                next_hc is None
                and 9 <= B * T <= 4096
                and not capture_snapshots
                and not is_tree
                and qwen4_hc_prefill_fused_enabled()
                and not (is_last_layer and (narrow_last or attn_narrow_last))
                and attn_hc is not None
                and mlp_hc is not None
                and attn_hc.supports_hc_multi_fused(h)
                and mlp_hc.supports_hc_multi_fused(h)
            ):
                cand_mhc = (
                    getattr(self.layers[i + 1], "attn_hyper_connection", None)
                    if (i + 1 < n_layers and self.layers[i + 1].ple is None)
                    else (self.hyper_connection_mixer if i + 1 == n_layers else None)
                )
                if (
                    cand_mhc is not None
                    and hasattr(cand_mhc, "supports_hc_multi_fused")
                    and cand_mhc.supports_hc_multi_fused(h)
                ):
                    next_multi_hc = cand_mhc
            tap_box: Optional[List[mx.array]] = (
                [] if (tap_order and tap_mode == "post_next_hc_mix" and i > 0 and (i - 1) in tap_set) else None
            )
            gdn_snap_dict: Optional[Dict[str, Any]] = None
            idx_snap_dict: Optional[Dict[str, Any]] = None
            if capture_snapshots and cache is not None:
                if layer.is_linear:
                    gdn_snap_dict = {}
                    cache._verify_gdn_snaps[i] = gdn_snap_dict
                else:
                    idx_snap_dict = {}
                    cache._verify_idx_snaps[i] = idx_snap_dict
            layer_kwargs: Dict[str, Any] = {
                "mask": mask,
                "layer_cache": cache.layer_caches[i] if cache is not None else None,
                "idx_cache": cache.idx_caches.get(i) if cache is not None else None,
                "ple_embeddings": ple_embeddings if layer.ple is not None else None,
                "ple_cache": cache.ple_cache if (cache is not None and layer.ple is not None) else None,
                "use_fused": self.use_fused,
                "pre_prologue": pre_pro,
                "next_hc": next_hc,
                "capture_snapshots": capture_snapshots,
                "gdn_snap_out": gdn_snap_dict,
                "idx_snap_out": idx_snap_dict,
                "ple_snap_out": ple_snap_dict if layer.ple is not None else None,
                "tap_out": tap_box,
            }
            if pre_multi_hc is not None:
                layer_kwargs["pre_multi_hc"] = pre_multi_hc
            if next_multi_hc is not None:
                layer_kwargs["next_multi_hc"] = next_multi_hc
            if narrow_last and is_last_layer and getattr(layer, "_supports_last_only", False):
                layer_kwargs["last_only"] = True
            if attn_narrow_last and is_last_layer and getattr(layer, "_supports_last_only", False):
                layer_kwargs["attn_last_only"] = True
            if is_tree:
                layer_kwargs["tree_plan"] = tree_plan
            res = layer(h, **layer_kwargs)
            if next_hc is not None:
                h, pre_pro = res
                pre_multi_hc = None
            elif next_multi_hc is not None:
                h, pre_multi_hc = res
                pre_pro = None
            else:
                h, pre_pro, pre_multi_hc = res, None, None
            if tap_box:
                captured_taps[i - 1] = tap_box[0]
            if tap_order and tap_mode == "layer_output_mean" and i in tap_set:
                captured_taps[i] = mx.mean(h.reshape(B, T, self.config.hc_count, self.config.hidden_size), axis=2)
            if eval_per_layer:
                # Recycle unpacked 256-expert FP16/BF16 buffers & per-layer cache graphs with a sliding async window!
                to_eval: List[Any] = [h]
                if pre_multi_hc is not None:
                    to_eval.append(pre_multi_hc[0])
                    to_eval.append(pre_multi_hc[1])
                    if pre_multi_hc[2] is not None:
                        to_eval.append(pre_multi_hc[2])
                if cache is not None:
                    lc = cache.layer_caches[i]
                    if lc is not None and hasattr(lc, "state"):
                        st = lc.state
                        if isinstance(st, (list, tuple)):
                            to_eval.extend(x for x in st if x is not None)
                        elif st is not None:
                            to_eval.append(st)
                    idx_d = cache.idx_caches.get(i)
                    if idx_d:
                        for key in ("pooled_keys", "partial_keys"):
                            arr = idx_d.get(key)
                            if arr is not None:
                                to_eval.append(arr)
                    if layer.ple is not None:
                        conv_st = cache.ple_cache.get("conv_state")
                        if conv_st is not None:
                            to_eval.append(conv_st)
                if tap_box:
                    to_eval.append(tap_box[0])
                elif tap_order and tap_mode == "layer_output_mean" and i in tap_set:
                    to_eval.append(captured_taps[i])
                if prefill_async_window > 0:
                    mx.async_eval(*to_eval)
                    pending_layer_evals.append(to_eval)
                    while len(pending_layer_evals) > prefill_async_window:
                        mx.eval(*pending_layer_evals.popleft())
                else:
                    mx.eval(to_eval)
            elif decode_async_cuts and i in decode_async_cuts:
                if pre_pro is not None:
                    mx.async_eval(h, pre_pro[0], pre_pro[1])
                elif pre_multi_hc is not None:
                    if pre_multi_hc[2] is not None:
                        mx.async_eval(h, pre_multi_hc[0], pre_multi_hc[1], pre_multi_hc[2])
                    else:
                        mx.async_eval(h, pre_multi_hc[0], pre_multi_hc[1])
                else:
                    mx.async_eval(h)

        if pre_pro is not None:
            h_out = self.hyper_connection_mixer.forward_from_prologue(h, pre_pro[0], pre_pro[1])
        elif pre_multi_hc is not None:
            h_out = self.hyper_connection_mixer.forward_from_normed_multi(
                h, pre_multi_hc[0], pre_multi_hc[1], None, batch_shape=(B, int(h.shape[1]))
            )
        else:
            h_out = self.hyper_connection_mixer(h)
        return _finalize_output(h_out)

    def __call__(
        self,
        input_ids: mx.array,
        cache: Optional[CoastlineQwen4Cache] = None,
        last_only: bool = False,
        variant: str = "auto",
        input_ids_np: Optional[np.ndarray] = None,
        tree_plan: Optional[Any] = None,
    ) -> mx.array:
        assert self.lm_head is not None
        h_out = self.forward_hidden(
            input_ids,
            cache=cache,
            variant=variant,
            input_ids_np=input_ids_np,
            last_only=last_only,
            tree_plan=tree_plan,
        )
        if last_only and h_out.shape[1] > 1:
            h_out = h_out[:, -1:, :]
        return self.lm_head(h_out)


# ==============================================================================
# 8. Loader & Auto Memory-Tier Selection
# ==============================================================================


def get_host_memory_gib() -> float:
    """Return host physical unified memory in GiB."""
    try:
        pages = int(os.sysconf("SC_PHYS_PAGES"))
        page_size = int(os.sysconf("SC_PAGE_SIZE"))
        if pages > 0 and page_size > 0:
            return (pages * page_size) / (1024.0 ** 3)
    except (ValueError, OSError, AttributeError):
        pass
    return 48.0


def resolve_engram_mode(engram_mode: str = "auto") -> str:
    """Resolve `auto` -> `metal_nocopy` (>=36 GiB), `cpu_mmap` (20-35 GiB), or `ssd_stream` (<=18 GiB)."""
    mode = str(engram_mode).lower().strip()
    if mode in ("metal_nocopy", "cpu_mmap", "ssd_stream"):
        return mode
    if mode != "auto":
        raise ValueError(
            f"Unsupported engram_mode={engram_mode!r}; expected 'auto', 'metal_nocopy', 'cpu_mmap', or 'ssd_stream'"
        )
    ram_gib = get_host_memory_gib()
    if ram_gib >= 36.0:
        return "metal_nocopy"
    if ram_gib >= 20.0:
        return "cpu_mmap"
    return "ssd_stream"


def resolve_kv_quant(kv_quant: str = "auto") -> str:
    """Resolve `auto` -> `tq4` (<=36 GiB unified RAM) or `bf16` (>36 GiB unified RAM)."""
    mode = str(kv_quant or "auto").lower().strip()
    if mode in ("bf16", "tq4"):
        return mode
    if mode != "auto":
        raise ValueError(
            f"Unsupported kv_quant={kv_quant!r}; expected 'auto', 'bf16', or 'tq4'"
        )
    return "tq4" if get_host_memory_gib() <= 36.0 else "bf16"


def resolve_qwen4_weight_paths(
    model_dir: Path,
    safetensors_path: Optional[str | Path] = None,
) -> Tuple[Path, Optional[Path]]:
    """Auto-detect Qwen4 decoder and Layer-2 Engram safetensors files."""
    if safetensors_path is not None:
        dec_path = Path(safetensors_path).expanduser()
    else:
        dec_candidates = [
            model_dir / "coastline_qwen4_35b_a3b_2p41bpw.safetensors",
            model_dir / "model.safetensors",
        ]
        dec_path = next((p for p in dec_candidates if p.is_file()), None)
        if dec_path is None:
            found = sorted(
                p for p in model_dir.glob("*.safetensors")
                if "engram" not in p.name.lower()
            )
            if not found:
                raise FileNotFoundError(f"No Qwen4 decoder .safetensors found in {model_dir}")
            dec_path = found[0]

    eng_candidates = [
        model_dir / "coastline_qwen4_35b_a3b_engram_4bit.safetensors",
        model_dir / "qwen4_engram_q4_0.safetensors",
    ]
    eng_path = next((p for p in eng_candidates if p.is_file()), None)
    if eng_path is None:
        found_eng = sorted(p for p in model_dir.glob("*engram*.safetensors"))
        eng_path = found_eng[0] if found_eng else None
    return dec_path, eng_path


def load_coastline_qwen4(
    model_dir: str | Path,
    *,
    safetensors_path: Optional[str | Path] = None,
    engram_mode: str = "auto",
    kv_quant: str = "bf16",
    use_soa: bool = True,
    use_indexed_moe: bool = True,
    use_fused_hc: bool = True,
    tune_shapes: bool = False,
    lut_mode: str = "paired",
    moe_lut_mode: Optional[str] = "l1_8k",
    moe_down_variant: str = "2d",
    load_engram: bool = True,
    max_layers: Optional[int] = None,
    use_megakernel: bool = True,
    verbose: bool = True,
) -> Tuple[CoastlineQwen4Model, Dict[str, Any]]:
    """Load Coastline Qwen4-35B-A3B 2.41-bit directly into MLX."""
    t0 = time.perf_counter()
    mdir = Path(model_dir)
    cfg = CoastlineQwen4Config.from_json(mdir / "config.json")
    if max_layers is not None:
        cfg.num_hidden_layers = int(max_layers)

    eff_engram_mode = resolve_engram_mode(engram_mode)
    eff_kv_quant = resolve_kv_quant(kv_quant)
    dec_path, eng_path = resolve_qwen4_weight_paths(mdir, safetensors_path=safetensors_path)

    engram_tbl = Qwen4Q4_0EngramTable(eng_path, mode=eff_engram_mode) if (load_engram and eng_path is not None and eng_path.exists()) else None
    model = CoastlineQwen4Model(cfg, engram_table=engram_tbl, kv_quant=eff_kv_quant)

    weights, metadata = mx.load(str(dec_path), format="safetensors", return_metadata=True)
    manifest = json.loads(metadata["manifest_json"])
    mk_moe = None
    mk_hc = False
    mk_gdn = False
    mk_qsa = False

    # Helper to build Qwen4QuantLinear from `dense.{key}.*`
    def make_dense(key: str, split_k: int = 1, num_sg: int = 2, lm_override: Optional[str] = None, mt_per_sg: int = 1) -> Qwen4QuantLinear:
        dm = manifest["dense"][key]
        m, n = int(dm["shape"][0]), int(dm["shape"][1])
        bpw = float(dm["bpw"])
        pk = weights.pop(f"dense.{key}.packed")
        ra = weights.pop(f"dense.{key}.row_alpha")
        lu = weights.pop(f"dense.{key}.lut")
        bi = weights.pop(f"dense.{key}.bias", None)
        eff_lm = lm_override if lm_override is not None else lut_mode
        return Qwen4QuantLinear(
            m=m, n=n, bpw=bpw, packed=pk, row_alpha=ra, lut=lu,
            basis_left=get_qwen4_basis(m, BACKBONE_LEFT_SEED),
            basis_right=get_qwen4_basis(n, BACKBONE_RIGHT_SEED),
            bias=bi, use_soa=use_soa, lut_mode=eff_lm, split_k=split_k, num_sg=num_sg, mt_per_sg=mt_per_sg,
        )

    # 1. Embed & LM head
    em = manifest["embed_tokens"]
    model.embed_tokens = Qwen4QuantEmbedding(
        packed=weights.pop("embed.packed"),
        row_alpha=weights.pop("embed.row_alpha"),
        lut=weights.pop("embed.lut"),
        hidden_size=int(em["shape"][1]),
        seed=int(em["seed"]),
    )
    eff_mk_moe = bool(use_megakernel) if mk_moe is None else bool(mk_moe)
    eff_mk_hc = False if mk_hc is None else bool(mk_hc)
    eff_mk_gdn = False if mk_gdn is None else bool(mk_gdn)
    eff_mk_qsa = False if mk_qsa is None else bool(mk_qsa)

    hm = manifest["lm_head"]
    model.lm_head = Qwen4QuantLMHead(
        packed=weights.pop("head.packed"),
        row_alpha=weights.pop("head.row_alpha"),
        lut=weights.pop("head.lut"),
        vocab_size=int(hm["shape"][0]),
        hidden_size=int(hm["shape"][1]),
        seed=int(hm["seed"]),
        use_soa=use_soa,
        lut_mode="tg8k" if use_megakernel else ("tg_32k_4bank" if tune_shapes else lut_mode),
        num_sg=4 if use_megakernel else (8 if tune_shapes else 4),
        mt_per_sg=1 if use_megakernel else (4 if tune_shapes else 1),
    )

    # 2. Top-level HyperConnection mixer
    hc_tg8k = resolve_qwen4_opt_flag("COASTLINE_QWEN4_HC_TG8K")
    hc_v2 = resolve_qwen4_opt_flag("COASTLINE_QWEN4_HC_V2")
    hc_fuse = resolve_qwen4_opt_flag("COASTLINE_QWEN4_HC_FUSE")
    if hc_tg8k and use_megakernel:
        hc_dn_lm = "tg8k"
        hc_dn_sk = 1
        hc_dn_sg = 2
        hc_up_lm = "tg8k"
        hc_up_sg = 4
    else:
        # M4 Max default: paired_2way with split_k=4, num_sg=1 -> 64 TGs across 40 cores
        hc_dn_lm = "paired" if use_megakernel else ("tg_32k_4bank" if tune_shapes else lut_mode)
        hc_dn_sk = 4 if use_megakernel else (1 if tune_shapes else 4)
        hc_dn_sg = 1 if use_megakernel else (4 if tune_shapes else 1)
        hc_up_lm = "paired" if use_megakernel else ("l1_8k" if tune_shapes else lut_mode)
        hc_up_sg = 2 if use_megakernel else (4 if tune_shapes else 2)

    eff_hc_fuse = bool(hc_fuse and hc_v2 and use_fused_hc and eff_mk_moe and use_soa)
    model.hyper_connection_mixer.use_fused_hc = bool(use_fused_hc)
    model.hyper_connection_mixer.use_hc_v2 = bool(hc_v2 and use_fused_hc)
    model.hyper_connection_mixer.use_hc_fuse = eff_hc_fuse
    model.hyper_connection_mixer.use_megakernel_hc = eff_mk_hc
    model.hyper_connection_mixer.hc_norm.load_raw_weight(weights.pop("raw.model.hyper_connection_mixer.hc_norm.weight"))
    model.hyper_connection_mixer.input_mix_weight_down = make_dense("top:hyper_connection_mixer.input_mix_weight_down", split_k=hc_dn_sk, num_sg=hc_dn_sg, lm_override=hc_dn_lm)
    model.hyper_connection_mixer.input_mix_weight_up = make_dense("top:hyper_connection_mixer.input_mix_weight_up", split_k=1, num_sg=hc_up_sg, lm_override=hc_up_lm)

    # 3. 40 Decoder Layers
    for i in range(cfg.num_hidden_layers):
        lyr = model.layers[i]
        pfx = f"raw.model.layers.{i}"

        # HyperConnections
        lyr.attn_hyper_connection.use_fused_hc = bool(use_fused_hc)
        lyr.attn_hyper_connection.use_hc_v2 = bool(hc_v2 and use_fused_hc)
        lyr.attn_hyper_connection.use_hc_fuse = eff_hc_fuse
        lyr.attn_hyper_connection.use_megakernel_hc = eff_mk_hc
        lyr.attn_hyper_connection.hc_norm.load_raw_weight(weights.pop(f"{pfx}.attn_hyper_connection.hc_norm.weight"))
        lyr.attn_hyper_connection.block_inject_weight = weights.pop(f"{pfx}.attn_hyper_connection.block_inject_weight.weight").astype(mx.bfloat16)
        lyr.attn_hyper_connection.input_mix_weight_down = make_dense(f"{i}:attn_hyper_connection.input_mix_weight_down", split_k=hc_dn_sk, num_sg=hc_dn_sg, lm_override=hc_dn_lm)
        lyr.attn_hyper_connection.input_mix_weight_up = make_dense(f"{i}:attn_hyper_connection.input_mix_weight_up", split_k=1, num_sg=hc_up_sg, lm_override=hc_up_lm)

        lyr.mlp_hyper_connection.use_fused_hc = bool(use_fused_hc)
        lyr.mlp_hyper_connection.use_hc_v2 = bool(hc_v2 and use_fused_hc)
        lyr.mlp_hyper_connection.use_hc_fuse = eff_hc_fuse
        lyr.mlp_hyper_connection.use_megakernel_hc = eff_mk_hc
        lyr.mlp_hyper_connection.hc_norm.load_raw_weight(weights.pop(f"{pfx}.mlp_hyper_connection.hc_norm.weight"))
        lyr.mlp_hyper_connection.block_inject_weight = weights.pop(f"{pfx}.mlp_hyper_connection.block_inject_weight.weight").astype(mx.bfloat16)
        lyr.mlp_hyper_connection.input_mix_weight_down = make_dense(f"{i}:mlp_hyper_connection.input_mix_weight_down", split_k=hc_dn_sk, num_sg=hc_dn_sg, lm_override=hc_dn_lm)
        lyr.mlp_hyper_connection.input_mix_weight_up = make_dense(f"{i}:mlp_hyper_connection.input_mix_weight_up", split_k=1, num_sg=hc_up_sg, lm_override=hc_up_lm)

        # PLE (Layer 1)
        if lyr.ple is not None:
            lyr.ple.use_fused_ple = bool(use_megakernel)
            ple_lm = "tg8k" if (hc_tg8k and use_megakernel) else None
            lyr.ple.key_proj = make_dense(f"{i}:ple.key_proj", split_k=1, num_sg=2, lm_override=ple_lm)
            lyr.ple.value_proj = make_dense(f"{i}:ple.value_proj", split_k=1, num_sg=2, lm_override=ple_lm)
            lyr.ple.norm_key.load_raw_weight(weights.pop(f"{pfx}.ple.norm_key.weight"))
            lyr.ple.norm_query.load_raw_weight(weights.pop(f"{pfx}.ple.norm_query.weight"))
            lyr.ple.norm_conv.load_raw_weight(weights.pop(f"{pfx}.ple.norm_conv.weight"))
            cw = weights.pop(f"{pfx}.ple.conv1d.weight")  # (8192, 1, 4)
            lyr.ple.conv_weight_2d = mx.contiguous(cw[:, 0, :].astype(mx.bfloat16))
            lyr.ple.layer_multipliers_np = np.asarray(weights.pop(f"buf.model.layers.{i}.ple.ple_embedding.layer_multipliers"), dtype=np.int64)
            lyr.ple.vocab_sizes_np = np.asarray(weights.pop(f"buf.model.layers.{i}.ple.ple_embedding.ngram_heads_vocab_sizes"), dtype=np.int64)
            lyr.ple.offsets_np = np.asarray(weights.pop(f"buf.model.layers.{i}.ple.ple_embedding.ngram_heads_offsets"), dtype=np.int64)
            lyr.ple.layer_multipliers_mx = mx.array(lyr.ple.layer_multipliers_np, dtype=mx.int64)
            lyr.ple.vocab_sizes_mx = mx.array(lyr.ple.vocab_sizes_np, dtype=mx.int64)
            lyr.ple.offsets_mx = mx.array(lyr.ple.offsets_np, dtype=mx.int64)
            if engram_tbl is not None:
                engram_tbl.bind_ple_layer(lyr.ple)

        # GDN or QSA (tg8k sg=4 wins 2.07x on cold-DRAM 3.00 bpw dense projections!)
        d_lm = "tg8k" if use_megakernel else None
        d_sk = 1 if use_megakernel else (2 if tune_shapes else 1)
        d_sg = 4 if (tune_shapes or use_megakernel) else 2
        gdn_v2 = resolve_qwen4_opt_flag("COASTLINE_QWEN4_GDN_V2")
        if lyr.is_linear:
            gdn = lyr.linear_attn
            assert gdn is not None
            gdn.use_megakernel_gdn = eff_mk_gdn
            gdn.use_gdn_v2 = bool(gdn_v2 and use_megakernel)
            gdn.in_proj_qkv = make_dense(f"{i}:linear_attn.in_proj_qkv", split_k=d_sk, num_sg=d_sg, lm_override=d_lm)
            gdn.in_proj_z = make_dense(f"{i}:linear_attn.in_proj_z", split_k=d_sk, num_sg=d_sg, lm_override=d_lm)
            gdn.out_proj = make_dense(f"{i}:linear_attn.out_proj", split_k=d_sk, num_sg=d_sg, lm_override=d_lm)
            gdn.in_proj_a_weight = weights.pop(f"{pfx}.linear_attn.in_proj_a.weight").astype(mx.bfloat16)
            gdn.in_proj_b_weight = weights.pop(f"{pfx}.linear_attn.in_proj_b.weight").astype(mx.bfloat16)
            gdn.in_proj_ab_weight = mx.contiguous(mx.concatenate([gdn.in_proj_a_weight, gdn.in_proj_b_weight], axis=0))
            gdn.set_conv_weight(weights.pop(f"{pfx}.linear_attn.conv1d.weight"))
            gdn.A_log = weights.pop(f"{pfx}.linear_attn.A_log").astype(mx.float32)
            gdn.dt_bias = weights.pop(f"{pfx}.linear_attn.dt_bias").astype(mx.float32)
            gdn.norm.load_raw_weight(weights.pop(f"{pfx}.linear_attn.norm.weight"))
        else:
            attn = lyr.self_attn
            assert attn is not None
            attn.use_megakernel_qsa = eff_mk_qsa
            attn.q_proj = make_dense(f"{i}:self_attn.q_proj", split_k=d_sk, num_sg=d_sg, lm_override=d_lm)
            attn.k_proj = make_dense(f"{i}:self_attn.k_proj", split_k=1, num_sg=4 if use_megakernel else 2, lm_override=d_lm)
            attn.v_proj = make_dense(f"{i}:self_attn.v_proj", split_k=1, num_sg=4 if use_megakernel else 2, lm_override=d_lm)
            attn.o_proj = make_dense(f"{i}:self_attn.o_proj", split_k=d_sk, num_sg=d_sg, lm_override=d_lm)
            attn.q_norm.load_raw_weight(weights.pop(f"{pfx}.self_attn.q_norm.weight"))
            attn.k_norm.load_raw_weight(weights.pop(f"{pfx}.self_attn.k_norm.weight"))
            attn.index_qk_weight = weights.pop(f"{pfx}.self_attn.indexer.index_qk_proj.weight").astype(mx.bfloat16)
            attn.idx_q_norm.load_raw_weight(weights.pop(f"{pfx}.self_attn.indexer.q_layernorm.weight"))
            attn.idx_k_norm.load_raw_weight(weights.pop(f"{pfx}.self_attn.indexer.k_layernorm.weight"))

        # MoE
        moe = lyr.mlp
        moe.use_megakernel_moe = eff_mk_moe
        moe.router_weight = weights.pop(f"{pfx}.mlp.gate.weight").astype(mx.bfloat16)
        moe.shared_gate_weight = weights.pop(f"{pfx}.mlp.shared_expert_gate.weight").astype(mx.bfloat16)
        sh_lm = "tg8k" if (hc_tg8k and use_megakernel) else None
        moe.shared_gate = make_dense(f"{i}:mlp.shared_expert.gate_proj", num_sg=1, lm_override=sh_lm)
        moe.shared_up = make_dense(f"{i}:mlp.shared_expert.up_proj", num_sg=1, lm_override=sh_lm)
        moe.shared_down = make_dense(f"{i}:mlp.shared_expert.down_proj", num_sg=2, lm_override=sh_lm)

        g_pk = weights.pop(f"moe.{i}.gate.packed")
        u_pk = weights.pop(f"moe.{i}.up.packed")
        d_pk = weights.pop(f"moe.{i}.down.packed")
        moe.gate_alpha = weights.pop(f"moe.{i}.gate.row_alpha").astype(mx.float16)
        moe.up_alpha = weights.pop(f"moe.{i}.up.row_alpha").astype(mx.float16)
        moe.down_alpha = weights.pop(f"moe.{i}.down.row_alpha").astype(mx.float16)
        moe.gate_luts = weights.pop(f"moe.{i}.gate.lut").astype(mx.float16)
        moe.up_luts = weights.pop(f"moe.{i}.up.lut").astype(mx.float16)
        moe.down_luts = weights.pop(f"moe.{i}.down.lut").astype(mx.float16)
        moe.gate_cid = weights.pop(f"moe.{i}.gate.cluster_id").astype(mx.uint8)
        moe.up_cid = weights.pop(f"moe.{i}.up.cluster_id").astype(mx.uint8)
        moe.down_cid = weights.pop(f"moe.{i}.down.cluster_id").astype(mx.uint8)
        moe.gate_cid_list = np.asarray(moe.gate_cid).tolist()
        moe.up_cid_list = np.asarray(moe.up_cid).tolist()
        moe.down_cid_list = np.asarray(moe.down_cid).tolist()

        eff_moe_lm = moe_lut_mode if moe_lut_mode is not None else lut_mode
        if use_soa:
            moe.gate_soa = repack_lane_soa_mlx(g_pk, cfg.moe_intermediate_size, cfg.hidden_size, 2.0)
            moe.up_soa = repack_lane_soa_mlx(u_pk, cfg.moe_intermediate_size, cfg.hidden_size, 2.0)
            moe.down_soa = repack_lane_soa_mlx(d_pk, cfg.hidden_size, cfg.moe_intermediate_size, 3.0)
            mx.eval(moe.gate_soa, moe.up_soa, moe.down_soa, moe._all_experts)
            del g_pk, u_pk, d_pk
            if eff_moe_lm == "paired":
                moe.gate_paired_luts = build_paired_lut_200(moe.gate_luts)
                moe.up_paired_luts = build_paired_lut_200(moe.up_luts)
                moe.down_paired_luts = build_paired_lut_300(moe.down_luts)
                mx.eval(moe.gate_paired_luts, moe.up_paired_luts, moe.down_paired_luts)
        else:
            moe.gate_packed = g_pk
            moe.up_packed = u_pk
            moe.down_packed = d_pk

        moe.use_indexed_moe = bool(use_indexed_moe)
        moe.moe_lut_mode = str(eff_moe_lm)
        moe.moe_down_variant = str(moe_down_variant)
        moe.use_prefill_moe_fp16 = resolve_qwen4_opt_flag("COASTLINE_QWEN4_PREFILL_MOE_FP16")
        moe.use_prefill_moe_hybrid = resolve_qwen4_opt_flag("COASTLINE_QWEN4_PREFILL_MOE_HYBRID")

    # Clear unused weights if max_layers < 40 and materialize all arrays on owning thread
    weights.clear()
    gc.collect()
    mx.eval(model.state)
    mx.synchronize()

    load_sec = time.perf_counter() - t0
    active_gb = round(mx.get_active_memory() / 1e9, 3)
    peak_gb = round(mx.get_peak_memory() / 1e9, 3)
    total_bytes = dec_path.stat().st_size + (eng_path.stat().st_size if (eng_path is not None and eng_path.is_file()) else 0)
    if verbose:
        print(
            f"[Coastline Qwen4] Loaded {cfg.num_hidden_layers}L in {load_sec:.2f}s | "
            f"engram={eff_engram_mode} | kv={model.kv_quant} | megakernel={use_megakernel} | "
            f"active={active_gb:.2f} GB | peak={peak_gb:.2f} GB"
        )
    info = {
        "arch": "qwen4_moe",
        "load_sec": round(load_sec, 2),
        "active_ram_gb": active_gb,
        "peak_ram_gb": peak_gb,
        "engram_mode": eff_engram_mode,
        "kv_quant": model.kv_quant,
        "use_soa": use_soa,
        "use_indexed_moe": use_indexed_moe,
        "use_megakernel": use_megakernel,
        "lut_mode": lut_mode,
        "audit": {"total_bytes": total_bytes},
    }
    return model, info
