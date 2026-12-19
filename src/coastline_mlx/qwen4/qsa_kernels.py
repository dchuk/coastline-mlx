"""Contiguous M1-M5 Metal Kernels for Qwen4-35B-A3B QSA Attention & Direct Vector SDPA.

Brings the transferable `mlxfast-qwen4-35b-a3b-engine` attention and QSA indexer
optimizations into `coastline-mlx` operating directly on contiguous `[B, H, L, D]`
KV tensors (zero paged-KV overhead, zero KV gather copies, standard Metal 3 +
`simdgroup_matrix<float, 8, 8>`, NO M5 NAX dependency; TG SRAM tuned for M1 Pro G13+):

  1. `qwen4_causal_softmax_prefill_sdpa` (`COASTLINE_QWEN4_CAUSAL_SOFTMAX_PREFILL`, default `"1"`):
     Blockwise `query_block_size=128` dense causal prefill slicing KV to
     `visible_end = past_len + q_off + q_cnt` (~37.5% fewer FLOPs, 4x lower score RAM)
     with single-launch fused causal mask + FP32 softmax (`256 B` TG SRAM).

  2. `qwen4_qsa_index_query_norm_rope` (`COASTLINE_QWEN4_QSA_FAST_INDEXER`, default `"1"`):
     Zero-TG-memory, zero-barrier `4 SG/TG` fused QSA indexer query RMSNorm + partial
     NeoX RoPE (`D=128, ROT=64`) using `uint2` aligned I/O, `precise::exp2` + `fast::cos/sin`,
     and `simd_shuffle_xor` partner exchange.

  3. `qwen4_qsa_indexer_select` (`COASTLINE_QWEN4_QSA_FAST_INDEXER`, default `"1"`):
     2-launch exact QSA block selector replacing 10+ unfused MLX ops + `argpartition` + `sort`:
       - Launch 1: low-TG-SRAM MMA scorer (`M <= 8`: 7.5 KB `DK=32` 2-SG strip; `M > 8`:
         13.5 KB `32x64` `DK=64` 4-SG tile) staging `pooled_k` once across all 4 heads with
         fused ReLU-sum, `1/sqrt(128)` scale, and strict causal block mask.
       - Launch 2: 256-thread 4-pass 8-bit radix top-k (`1.1 KB` TG SRAM) emitting
         already-ascending `int32` `[B, M, k_sel]` with `-1` sentinels for masked slots.

  4. `qwen4_qsa_sparse_prefill_split` (`COASTLINE_QWEN4_QSA_SPARSE_SPLIT`, default `"1"`):
     Exact per-query GQA=8 (`16Q/2KV, D=256`) sparse prefill reading contiguous KV
     directly (zero gather copy, zero dense boolean mask, `11.4 KB` TG SRAM on BF16/FP16).

  5. `qwen4_qsa_sparse_decode_parallel` (`COASTLINE_QWEN4_QSA_PARALLEL_DECODE`, default `"1"`):
     2-launch `WM=1` (32 threads/TG, zero idle SG waste on GQA=8) contiguous-KV sparse
     decode/verify: parallel QK score tiles (`11.5 KB` TG SRAM) + `OPARTS=16/32` parallel
     output-dim ordered `exp2` online-softmax PV (`6.5 KB` / `4.5 KB` TG SRAM, zero split-K drift).

  6. `qwen4_direct_vector_sdpa` (`COASTLINE_QWEN4_DIRECT_VECTOR_SDPA`, default `"1"`):
     Contiguous `D=256` vector SDPA (`1 <= L_q <= 8`, causal) with selectable `HPT=1/2`,
     `UNR=2` key unrolling, `BDP=33` bank-conflict-free multi-bank transpose (3-5 barriers),
     multi-lane parallel divide/store, and optional fused `out * sigmoid(gate)` epilogue.
"""

from __future__ import annotations

import functools
import math
import os
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import mlx.core as mx

__all__ = [
    "qwen4_causal_softmax_prefill_enabled",
    "qwen4_qsa_fast_indexer_enabled",
    "qwen4_qsa_score_m12_enabled",
    "qwen4_qsa_topk_bitonic_enabled",
    "qwen4_qsa_gqa8_attn_enabled",
    "qwen4_qsa_sparse_split_enabled",
    "qwen4_qsa_parallel_decode_enabled",
    "qwen4_direct_vector_sdpa_enabled",
    "qwen4_causal_softmax_prefill_sdpa",
    "qwen4_qsa_index_query_norm_rope",
    "qwen4_qsa_pool_aligned",
    "qwen4_qsa_indexer_select",
    "qwen4_qsa_dense_gqa8_attention",
    "qwen4_qsa_sparse_prefill_split",
    "qwen4_qsa_sparse_decode_parallel",
    "qwen4_qsa_compact_kv_rows",
    "qwen4_direct_vector_sdpa",
]


# ==============================================================================
# Environment Flags & Small Constant Buffer Caches
# ==============================================================================


def _parse_bool_env(env_name: str, default: bool = True) -> bool:
    raw = os.environ.get(env_name)
    if raw is None:
        return default
    norm = raw.strip().lower()
    if norm in ("", "auto"):
        return default
    if norm in ("1", "true", "yes", "on"):
        return True
    if norm in ("0", "false", "no", "off"):
        return False
    raise ValueError(
        f"Invalid {env_name}={raw!r}; expected auto, 1/0, true/false, yes/no, or on/off."
    )


def qwen4_causal_softmax_prefill_enabled() -> bool:
    """Return True unless disabled via `COASTLINE_QWEN4_CAUSAL_SOFTMAX_PREFILL=0`."""
    return _parse_bool_env("COASTLINE_QWEN4_CAUSAL_SOFTMAX_PREFILL", default=True)


def qwen4_qsa_fast_indexer_enabled() -> bool:
    """Return True unless disabled via `COASTLINE_QWEN4_QSA_FAST_INDEXER=0`."""
    return _parse_bool_env("COASTLINE_QWEN4_QSA_FAST_INDEXER", default=True)


def qwen4_qsa_score_m12_enabled() -> bool:
    """Return True unless disabled via `COASTLINE_QWEN4_QSA_SCORE_M12=0`.

    Enables the 16-block/TG SRAM-cached QSA scorer (`TG=128`, 4 blocks/SG, `1-2 KB` TG SRAM,
    0 inner barriers, 4-block ILP) inside `qwen4_qsa_indexer_select` for `M <= 2`.
    """
    return _parse_bool_env("COASTLINE_QWEN4_QSA_SCORE_M12", default=True)


def qwen4_qsa_topk_bitonic_enabled() -> bool:
    """Opt-in flag `COASTLINE_QWEN4_QSA_TOPK_BITONIC` (default False on G13: 1.1 KB 4-pass radix beats 10.64 KB 512-thr bitonic by +10.6%..+19.1%).

    When set to `1`, enables the SRAM-aliased 2-pass 11-bit parallel-scan + 14-barrier 512-elem
    register-shuffle bitonic Top-K kernel (`10.64 KB` TG SRAM) inside `qwen4_qsa_indexer_select`.
    """
    return _parse_bool_env("COASTLINE_QWEN4_QSA_TOPK_BITONIC", default=False)


def qwen4_qsa_gqa8_attn_enabled() -> bool:
    """Return True unless disabled via `COASTLINE_QWEN4_QSA_GQA8_ATTN=0`.

    Enables shared-KV GQA=8 BF16/FP16 attention (`qwen4_qsa_dense_gqa8_attention`,
    `4.0 KB` TG SRAM, 4-tok block online-softmax, unified dense/sparse + optional fused gate).
    """
    return _parse_bool_env("COASTLINE_QWEN4_QSA_GQA8_ATTN", default=True)


def qwen4_qsa_sparse_split_enabled() -> bool:
    """Opt-in flag `COASTLINE_QWEN4_QSA_SPARSE_SPLIT` (default False on G13: Steel MMA beats scalar FMA by +4.1% at 4K)."""
    return _parse_bool_env("COASTLINE_QWEN4_QSA_SPARSE_SPLIT", default=False)


def qwen4_qsa_parallel_decode_enabled() -> bool:
    """Opt-in flag `COASTLINE_QWEN4_QSA_PARALLEL_DECODE` (default False on G13: masked SDPA + fast indexer wins +1.7% at 6K)."""
    return _parse_bool_env("COASTLINE_QWEN4_QSA_PARALLEL_DECODE", default=False)


def qwen4_direct_vector_sdpa_enabled() -> bool:
    """Return True unless disabled via `COASTLINE_QWEN4_DIRECT_VECTOR_SDPA=0`."""
    return _parse_bool_env("COASTLINE_QWEN4_DIRECT_VECTOR_SDPA", default=True)


def _resolve_value_partitions(requested: Optional[int]) -> int:
    if requested is not None:
        val = int(requested)
        if val not in (8, 16, 32):
            raise ValueError(f"value_partitions must be one of 8, 16, 32; got {val}")
        return val
    raw = os.environ.get("COASTLINE_QWEN4_QSA_VALUE_PARTITIONS")
    if raw is not None and raw.strip():
        val = int(raw.strip())
        if val not in (8, 16, 32):
            raise ValueError(
                f"Invalid COASTLINE_QWEN4_QSA_VALUE_PARTITIONS={raw!r}; expected 8, 16, or 32."
            )
        return val
    return 16


@functools.lru_cache(maxsize=256)
def _get_i32_params(*vals: int) -> mx.array:
    return mx.array(list(vals), dtype=mx.int32)


@functools.lru_cache(maxsize=128)
def _get_f32_buf(val: float) -> mx.array:
    return mx.array([float(val)], dtype=mx.float32)


_DUMMY_GATE_CACHE: Dict[mx.Dtype, mx.array] = {}
_DUMMY_I32_ONE: Optional[mx.array] = None


def _get_dummy_gate(dtype: mx.Dtype) -> mx.array:
    arr = _DUMMY_GATE_CACHE.get(dtype)
    if arr is None:
        arr = mx.zeros((1,), dtype=dtype)
        _DUMMY_GATE_CACHE[dtype] = arr
    return arr


def _get_dummy_i32() -> mx.array:
    global _DUMMY_I32_ONE
    if _DUMMY_I32_ONE is None:
        _DUMMY_I32_ONE = mx.zeros((1,), dtype=mx.int32)
    return _DUMMY_I32_ONE


def _offset_to_int(offset: Union[int, mx.array]) -> int:
    if isinstance(offset, mx.array):
        if offset.size != 1:
            raise ValueError(f"offset must be a scalar, got shape {offset.shape}")
        return int(offset.item())
    return int(offset)


def _offset_to_i32_scalar(offset: Union[int, mx.array]) -> Union[int, mx.array]:
    if isinstance(offset, mx.array):
        if offset.size != 1:
            raise ValueError(f"offset must be a scalar, got shape {offset.shape}")
        return offset.reshape(()).astype(mx.int32)
    return int(offset)


# ==============================================================================
# Shared Metal Headers (Type-Safe Vector I/O + 8x8 MMA Tile Helpers)
# ==============================================================================

_QSA_IO_HEADER = r"""
#include <metal_stdlib>
#include <metal_simdgroup>
#include <metal_simdgroup_matrix>
#include <metal_atomic>
using namespace metal;

#ifndef M_LOG2E_F
#define M_LOG2E_F 1.4426950408889634f
#endif

#define QSA_PRAGMA_UNROLL _Pragma("clang loop unroll(full)")

inline float qsa_neg_flt_max() {
    return as_type<float>(uint(0xFF7FFFFFu));
}

inline float qsa_sigmoid_f32(float x) {
    const float y = 1.0f / (1.0f + metal::precise::exp(metal::fabs(x)));
    return (x < 0.0f) ? y : (1.0f - y);
}

inline uint qwen4_ordered_key_32(float x) {
    uint bits = as_type<uint>(x);
    if ((bits & 0x7fffffffu) == 0u) {
        bits = 0u;
    }
    return (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
}

// Type-safe 2-element load to float2 (32-bit coalesced load on 16-bit types when aligned).
template <typename T>
inline float2 qsa_load2_f32(const device T* ptr) {
    return float2(float(ptr[0]), float(ptr[1]));
}

template <>
inline float2 qsa_load2_f32<half>(const device half* ptr) {
    if ((reinterpret_cast<ulong>(ptr) & 3ul) == 0ul) {
        const ushort2 u = as_type<ushort2>(*reinterpret_cast<const device uint*>(ptr));
        return float2(float(as_type<half>(u.x)), float(as_type<half>(u.y)));
    }
    return float2(float(ptr[0]), float(ptr[1]));
}

template <>
inline float2 qsa_load2_f32<bfloat16_t>(const device bfloat16_t* ptr) {
    if ((reinterpret_cast<ulong>(ptr) & 3ul) == 0ul) {
        const ushort2 u = as_type<ushort2>(*reinterpret_cast<const device uint*>(ptr));
        return float2(float(as_type<bfloat16_t>(u.x)), float(as_type<bfloat16_t>(u.y)));
    }
    return float2(float(ptr[0]), float(ptr[1]));
}

// Type-safe 4-element load to float[4] (`uint2` on 16-bit, `float4` on float32).
template <typename T>
inline void qsa_load4_f32(const device T* ptr, thread float* out) {
    QSA_PRAGMA_UNROLL
    for (int i = 0; i < 4; ++i) out[i] = float(ptr[i]);
}

template <>
inline void qsa_load4_f32<float>(const device float* ptr, thread float* out) {
    if ((reinterpret_cast<ulong>(ptr) & 15ul) == 0ul) {
        const float4 v = *reinterpret_cast<const device float4*>(ptr);
        out[0] = v.x; out[1] = v.y; out[2] = v.z; out[3] = v.w;
    } else {
        QSA_PRAGMA_UNROLL
        for (int i = 0; i < 4; ++i) out[i] = ptr[i];
    }
}

template <>
inline void qsa_load4_f32<half>(const device half* ptr, thread float* out) {
    if ((reinterpret_cast<ulong>(ptr) & 7ul) == 0ul) {
        const uint2 v2 = *reinterpret_cast<const device uint2*>(ptr);
        const ushort2 u0 = as_type<ushort2>(v2.x);
        const ushort2 u1 = as_type<ushort2>(v2.y);
        out[0] = float(as_type<half>(u0.x));
        out[1] = float(as_type<half>(u0.y));
        out[2] = float(as_type<half>(u1.x));
        out[3] = float(as_type<half>(u1.y));
    } else {
        QSA_PRAGMA_UNROLL
        for (int i = 0; i < 4; ++i) out[i] = float(ptr[i]);
    }
}

template <>
inline void qsa_load4_f32<bfloat16_t>(const device bfloat16_t* ptr, thread float* out) {
    if ((reinterpret_cast<ulong>(ptr) & 7ul) == 0ul) {
        const uint2 v2 = *reinterpret_cast<const device uint2*>(ptr);
        const ushort2 u0 = as_type<ushort2>(v2.x);
        const ushort2 u1 = as_type<ushort2>(v2.y);
        out[0] = float(as_type<bfloat16_t>(u0.x));
        out[1] = float(as_type<bfloat16_t>(u0.y));
        out[2] = float(as_type<bfloat16_t>(u1.x));
        out[3] = float(as_type<bfloat16_t>(u1.y));
    } else {
        QSA_PRAGMA_UNROLL
        for (int i = 0; i < 4; ++i) out[i] = float(ptr[i]);
    }
}

// Type-safe 4-element store from float[4] (`uint2` on 16-bit, `float4` on float32).
template <typename T>
inline void qsa_store4_f32(device T* ptr, const thread float* inp) {
    QSA_PRAGMA_UNROLL
    for (int i = 0; i < 4; ++i) ptr[i] = static_cast<T>(inp[i]);
}

template <>
inline void qsa_store4_f32<float>(device float* ptr, const thread float* inp) {
    if ((reinterpret_cast<ulong>(ptr) & 15ul) == 0ul) {
        *reinterpret_cast<device float4*>(ptr) = float4(inp[0], inp[1], inp[2], inp[3]);
    } else {
        QSA_PRAGMA_UNROLL
        for (int i = 0; i < 4; ++i) ptr[i] = inp[i];
    }
}

template <>
inline void qsa_store4_f32<half>(device half* ptr, const thread float* inp) {
    if ((reinterpret_cast<ulong>(ptr) & 7ul) == 0ul) {
        const ushort2 u0(as_type<ushort>(half(inp[0])), as_type<ushort>(half(inp[1])));
        const ushort2 u1(as_type<ushort>(half(inp[2])), as_type<ushort>(half(inp[3])));
        *reinterpret_cast<device uint2*>(ptr) = uint2(as_type<uint>(u0), as_type<uint>(u1));
    } else {
        QSA_PRAGMA_UNROLL
        for (int i = 0; i < 4; ++i) ptr[i] = half(inp[i]);
    }
}

template <>
inline void qsa_store4_f32<bfloat16_t>(device bfloat16_t* ptr, const thread float* inp) {
    if ((reinterpret_cast<ulong>(ptr) & 7ul) == 0ul) {
        const ushort2 u0(as_type<ushort>(bfloat16_t(inp[0])), as_type<ushort>(bfloat16_t(inp[1])));
        const ushort2 u1(as_type<ushort>(bfloat16_t(inp[2])), as_type<ushort>(bfloat16_t(inp[3])));
        *reinterpret_cast<device uint2*>(ptr) = uint2(as_type<uint>(u0), as_type<uint>(u1));
    } else {
        QSA_PRAGMA_UNROLL
        for (int i = 0; i < 4; ++i) ptr[i] = bfloat16_t(inp[i]);
    }
}

// Type-safe 8-element load to float[8] (`uint4` on 16-bit, `float4` x 2 on float32).
template <typename T>
inline void qsa_load8_f32(const device T* ptr, thread float* out) {
    QSA_PRAGMA_UNROLL
    for (int i = 0; i < 8; ++i) out[i] = float(ptr[i]);
}

template <>
inline void qsa_load8_f32<float>(const device float* ptr, thread float* out) {
    if ((reinterpret_cast<ulong>(ptr) & 15ul) == 0ul) {
        const float4 a = *reinterpret_cast<const device float4*>(ptr);
        const float4 b = *reinterpret_cast<const device float4*>(ptr + 4);
        out[0] = a.x; out[1] = a.y; out[2] = a.z; out[3] = a.w;
        out[4] = b.x; out[5] = b.y; out[6] = b.z; out[7] = b.w;
    } else {
        QSA_PRAGMA_UNROLL
        for (int i = 0; i < 8; ++i) out[i] = ptr[i];
    }
}

template <>
inline void qsa_load8_f32<half>(const device half* ptr, thread float* out) {
    if ((reinterpret_cast<ulong>(ptr) & 15ul) == 0ul) {
        const uint4 p = *reinterpret_cast<const device uint4*>(ptr);
        const ushort2 a = as_type<ushort2>(p.x);
        const ushort2 b = as_type<ushort2>(p.y);
        const ushort2 c = as_type<ushort2>(p.z);
        const ushort2 d = as_type<ushort2>(p.w);
        out[0] = float(as_type<half>(a.x)); out[1] = float(as_type<half>(a.y));
        out[2] = float(as_type<half>(b.x)); out[3] = float(as_type<half>(b.y));
        out[4] = float(as_type<half>(c.x)); out[5] = float(as_type<half>(c.y));
        out[6] = float(as_type<half>(d.x)); out[7] = float(as_type<half>(d.y));
    } else {
        QSA_PRAGMA_UNROLL
        for (int i = 0; i < 8; ++i) out[i] = float(ptr[i]);
    }
}

template <>
inline void qsa_load8_f32<bfloat16_t>(const device bfloat16_t* ptr, thread float* out) {
    if ((reinterpret_cast<ulong>(ptr) & 15ul) == 0ul) {
        const uint4 p = *reinterpret_cast<const device uint4*>(ptr);
        const ushort2 a = as_type<ushort2>(p.x);
        const ushort2 b = as_type<ushort2>(p.y);
        const ushort2 c = as_type<ushort2>(p.z);
        const ushort2 d = as_type<ushort2>(p.w);
        out[0] = float(as_type<bfloat16_t>(a.x)); out[1] = float(as_type<bfloat16_t>(a.y));
        out[2] = float(as_type<bfloat16_t>(b.x)); out[3] = float(as_type<bfloat16_t>(b.y));
        out[4] = float(as_type<bfloat16_t>(c.x)); out[5] = float(as_type<bfloat16_t>(c.y));
        out[6] = float(as_type<bfloat16_t>(d.x)); out[7] = float(as_type<bfloat16_t>(d.y));
    } else {
        QSA_PRAGMA_UNROLL
        for (int i = 0; i < 8; ++i) out[i] = float(ptr[i]);
    }
}

// Alignment-safe 16-byte raw load of 8 x 16-bit elements (for half / bfloat16_t).
template <typename T>
inline uint4 qsa_load_u4_16bit(const device T* ptr) {
    if ((reinterpret_cast<ulong>(ptr) & 15ul) == 0ul) {
        return *reinterpret_cast<const device uint4*>(ptr);
    }
    const device packed_ushort4* p = reinterpret_cast<const device packed_ushort4*>(ptr);
    const packed_ushort4 lo = p[0];
    const packed_ushort4 hi = p[1];
    return uint4(
        uint(lo.x) | (uint(lo.y) << 16),
        uint(lo.z) | (uint(lo.w) << 16),
        uint(hi.x) | (uint(hi.y) << 16),
        uint(hi.z) | (uint(hi.w) << 16));
}

// Type-safe 8-element copy from device -> 16B-aligned threadgroup memory.
template <typename T>
inline void qsa_copy8_dev_to_tg(const device T* src, threadgroup T* dst) {
    QSA_PRAGMA_UNROLL
    for (int i = 0; i < 8; ++i) dst[i] = src[i];
}

template <>
inline void qsa_copy8_dev_to_tg<float>(const device float* src, threadgroup float* dst) {
    if ((reinterpret_cast<ulong>(src) & 15ul) == 0ul) {
        *reinterpret_cast<threadgroup float4*>(dst) = *reinterpret_cast<const device float4*>(src);
        *reinterpret_cast<threadgroup float4*>(dst + 4) = *reinterpret_cast<const device float4*>(src + 4);
    } else {
        QSA_PRAGMA_UNROLL
        for (int i = 0; i < 8; ++i) dst[i] = src[i];
    }
}

template <>
inline void qsa_copy8_dev_to_tg<half>(const device half* src, threadgroup half* dst) {
    *reinterpret_cast<threadgroup uint4*>(dst) = qsa_load_u4_16bit<half>(src);
}

template <>
inline void qsa_copy8_dev_to_tg<bfloat16_t>(const device bfloat16_t* src, threadgroup bfloat16_t* dst) {
    *reinterpret_cast<threadgroup uint4*>(dst) = qsa_load_u4_16bit<bfloat16_t>(src);
}

template <typename T>
inline void qsa_zero8_tg(threadgroup T* dst) {
    QSA_PRAGMA_UNROLL
    for (int i = 0; i < 8; ++i) dst[i] = T(0);
}

template <>
inline void qsa_zero8_tg<float>(threadgroup float* dst) {
    *reinterpret_cast<threadgroup float4*>(dst) = float4(0.0f);
    *reinterpret_cast<threadgroup float4*>(dst + 4) = float4(0.0f);
}

template <>
inline void qsa_zero8_tg<half>(threadgroup half* dst) {
    *reinterpret_cast<threadgroup uint4*>(dst) = uint4(0u);
}

template <>
inline void qsa_zero8_tg<bfloat16_t>(threadgroup bfloat16_t* dst) {
    *reinterpret_cast<threadgroup uint4*>(dst) = uint4(0u);
}

// Type-safe unpack of 8 x 16-bit elements from uint4 into float[8].
template <typename T>
inline void qsa_unpack8_16bit(uint4 p, thread float* out) {
    const ushort2 a = as_type<ushort2>(p.x);
    const ushort2 b = as_type<ushort2>(p.y);
    const ushort2 c = as_type<ushort2>(p.z);
    const ushort2 d = as_type<ushort2>(p.w);
    out[0] = float(as_type<T>(a.x)); out[1] = float(as_type<T>(a.y));
    out[2] = float(as_type<T>(b.x)); out[3] = float(as_type<T>(b.y));
    out[4] = float(as_type<T>(c.x)); out[5] = float(as_type<T>(c.y));
    out[6] = float(as_type<T>(d.x)); out[7] = float(as_type<T>(d.y));
}
"""

_QSA_MMA_HEADER = _QSA_IO_HEADER + r"""
struct QsaMaxOp {
    template <typename U>
    inline static U apply(U x, U y) { return metal::max(x, y); }
};
struct QsaSumOp {
    template <typename U>
    inline static U apply(U x, U y) { return x + y; }
};
struct QsaMulOp {
    template <typename U>
    inline static U apply(U x, U y) { return x * y; }
};
struct QsaExpSubOp {
    template <typename U>
    inline static U apply(U x, U y) { return metal::fast::exp2(x - y); }
};
struct QsaDivOp {
    template <typename U>
    inline static U apply(U x, U y) { return x / y; }
};

template <typename Acc>
struct QsaBaseMMAFrag {
    static constant constexpr int kFragRows = 8;
    static constant constexpr int kFragCols = 8;
    static constant constexpr int kElemsPerFrag = 2;
    static constant constexpr int kElemRows = 1;
    static constant constexpr int kElemCols = 2;
    typedef metal::simdgroup_matrix<Acc, 8, 8> mat_type;
    typedef metal::vec<Acc, 2> frag_type;

    inline static short2 get_coord(ushort simd_lane_id) {
        const short qid = simd_lane_id / 4;
        const short fm = (qid & 4) + ((simd_lane_id / 2) % 4);
        const short fn = (qid & 2) * 2 + (simd_lane_id % 2) * 2;
        return short2{fn, fm};
    }

    template <typename SrcPtrType>
    inline static void load(
        thread frag_type& dst, SrcPtrType src, int str_x, int str_y
    ) {
        QSA_PRAGMA_UNROLL
        for (short i = 0; i < kElemRows; ++i) {
            QSA_PRAGMA_UNROLL
            for (short j = 0; j < kElemCols; ++j) {
                dst[i * kElemCols + j] = static_cast<Acc>(src[i * str_x + j * str_y]);
            }
        }
    }

    template <typename U>
    inline static void store_safe(
        const thread frag_type& src,
        device U* dst,
        int str_x,
        int str_y,
        short lim_x,
        short lim_y,
        int off_x,
        int off_y
    ) {
        QSA_PRAGMA_UNROLL
        for (short i = 0; i < kElemRows; ++i) {
            QSA_PRAGMA_UNROLL
            for (short j = 0; j < kElemCols; ++j) {
                if ((off_x + i) < lim_x && (off_y + j) < lim_y) {
                    dst[(off_x + i) * str_x + (off_y + j) * str_y] =
                        static_cast<U>(src[i * kElemCols + j]);
                }
            }
        }
    }

    inline static void mma(
        thread frag_type& D,
        const thread frag_type& A,
        const thread frag_type& B,
        const thread frag_type& C
    ) {
        mat_type D_mat;
        mat_type A_mat;
        mat_type B_mat;
        mat_type C_mat;
        A_mat.thread_elements()[0] = A[0];
        A_mat.thread_elements()[1] = A[1];
        B_mat.thread_elements()[0] = B[0];
        B_mat.thread_elements()[1] = B[1];
        C_mat.thread_elements()[0] = C[0];
        C_mat.thread_elements()[1] = C[1];
        metal::simdgroup_multiply_accumulate(D_mat, A_mat, B_mat, C_mat);
        D[0] = D_mat.thread_elements()[0];
        D[1] = D_mat.thread_elements()[1];
    }

    template <typename Op>
    inline static void row_reduce(
        const thread frag_type& inp, thread Acc* reduced
    ) {
        Acc thr = Op::apply(inp.x, inp.y);
        Acc qgr = metal::simd_shuffle_xor(thr, ushort(1));
        qgr = Op::apply(thr, qgr);
        Acc sgr = metal::simd_shuffle_xor(qgr, ushort(8));
        sgr = Op::apply(qgr, sgr);
        reduced[0] = Op::apply(reduced[0], sgr);
    }

    template <typename Op>
    inline static void row_bin_op(
        thread frag_type& inp, const thread Acc* row_vals
    ) {
        inp[0] = Op::apply(inp[0], row_vals[0]);
        inp[1] = Op::apply(inp[1], row_vals[0]);
    }
};

template <typename Acc, int kTileRows_, int kTileCols_>
struct QsaMMATile {
    using Frag = QsaBaseMMAFrag<Acc>;
    using frag_type = typename Frag::frag_type;
    static constant constexpr int kFragRows = 8;
    static constant constexpr int kFragCols = 8;
    static constant constexpr int kTileRows = kTileRows_;
    static constant constexpr int kTileCols = kTileCols_;
    static constant constexpr int kNumFrags = kTileRows_ * kTileCols_;
    static constant constexpr int kElemsPerTile = kNumFrags * 2;
    static constant constexpr int kRowsPerThread = kTileRows_;
    frag_type val_frags[kNumFrags];

    inline void clear() thread {
        QSA_PRAGMA_UNROLL
        for (short i = 0; i < kNumFrags; ++i) {
            val_frags[i] = frag_type(0);
        }
    }

    inline thread frag_type& frag_at(short i, short j) thread {
        return val_frags[i * kTileCols + j];
    }

    inline thread Acc* elems() thread {
        return reinterpret_cast<thread Acc*>(val_frags);
    }

    template <typename Op>
    inline void row_reduce(thread Acc vals[kRowsPerThread]) const thread {
        QSA_PRAGMA_UNROLL
        for (short i = 0; i < kTileRows; ++i) {
            QSA_PRAGMA_UNROLL
            for (short j = 0; j < kTileCols; ++j) {
                Frag::template row_reduce<Op>(val_frags[i * kTileCols + j], &vals[i]);
            }
        }
    }

    template <typename Op>
    inline void row_bin_op(const thread Acc vals[kRowsPerThread]) thread {
        QSA_PRAGMA_UNROLL
        for (short i = 0; i < kTileRows; ++i) {
            QSA_PRAGMA_UNROLL
            for (short j = 0; j < kTileCols; ++j) {
                Frag::template row_bin_op<Op>(val_frags[i * kTileCols + j], &vals[i]);
            }
        }
    }

    template <typename U, int w_x, int w_y, int str_x, int str_y>
    inline void load(const threadgroup U* src) thread {
        QSA_PRAGMA_UNROLL
        for (short i = 0; i < kTileRows; ++i) {
            QSA_PRAGMA_UNROLL
            for (short j = 0; j < kTileCols; ++j) {
                Frag::load(
                    frag_at(i, j),
                    &(src[(i * kFragRows) * w_x * str_x + (j * kFragCols) * w_y * str_y]),
                    str_x,
                    str_y);
            }
        }
    }

    template <typename U, int w_x, int w_y>
    inline void store_safe(device U* dst, int ld, short2 dims) const thread {
        QSA_PRAGMA_UNROLL
        for (int i = 0; i < kTileRows; ++i) {
            QSA_PRAGMA_UNROLL
            for (int j = 0; j < kTileCols; ++j) {
                Frag::store_safe(
                    val_frags[i * kTileCols + j],
                    dst,
                    ld,
                    1,
                    dims.y,
                    dims.x,
                    (i * kFragRows) * w_x,
                    (j * kFragCols) * w_y);
            }
        }
    }
};

template <typename Acc, int M, int N, int K>
inline void qsa_tile_matmad(
    thread QsaMMATile<Acc, M, N>& D,
    const thread QsaMMATile<Acc, M, K>& A,
    const thread QsaMMATile<Acc, K, N>& B,
    const thread QsaMMATile<Acc, M, N>& C
) {
    QSA_PRAGMA_UNROLL
    for (short m = 0; m < M; ++m) {
        QSA_PRAGMA_UNROLL
        for (short n = 0; n < N; ++n) {
            short n_serp = (m % 2) ? (N - 1 - n) : n;
            QSA_PRAGMA_UNROLL
            for (short k = 0; k < K; ++k) {
                QsaBaseMMAFrag<Acc>::mma(
                    D.frag_at(m, n_serp),
                    A.val_frags[m * K + k],
                    B.val_frags[k * N + n_serp],
                    C.val_frags[m * N + n_serp]);
            }
        }
    }
}
"""


# ==============================================================================
# 1. Wave 1.6: Blockwise Causal Softmax Prefill SDPA (256 B TG SRAM)
# ==============================================================================

_CAUSAL_SOFTMAX_PRECISE_SRC = r"""
    constexpr int N_READS = 4;
    constexpr int SIMD_SIZE = 32;
    const int ql = params[0];
    const int axis_size = params[1];
    const uint row_id = threadgroup_position_in_grid.y;
    const int lid = int(thread_position_in_threadgroup.x);
    const uint simd_lane_id = thread_index_in_simdgroup;
    const uint simd_group_id = simdgroup_index_in_threadgroup;
    const int q_pos = int(row_id % uint(ql)) + (axis_size - ql);

    threadgroup float local_max[SIMD_SIZE];
    threadgroup float local_normalizer[SIMD_SIZE];

    float ld[N_READS];
    const device T* in = inp + size_t(row_id) * size_t(axis_size) + size_t(lid * N_READS);
    const int base_j = lid * N_READS;
    if (base_j + N_READS <= axis_size) {
        QSA_PRAGMA_UNROLL
        for (int i = 0; i < N_READS; ++i) {
            const int j = base_j + i;
            ld[i] = (j <= q_pos) ? float(in[i]) : -INFINITY;
        }
    } else {
        QSA_PRAGMA_UNROLL
        for (int i = 0; i < N_READS; ++i) {
            const int j = base_j + i;
            ld[i] = (j < axis_size && j <= q_pos) ? float(in[i]) : -INFINITY;
        }
    }

    if (simd_group_id == 0u) {
        local_max[simd_lane_id] = -INFINITY;
        local_normalizer[simd_lane_id] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float maxval = -INFINITY;
    QSA_PRAGMA_UNROLL
    for (int i = 0; i < N_READS; ++i) {
        maxval = metal::max(maxval, ld[i]);
    }
    maxval = metal::simd_max(maxval);
    if (simd_lane_id == 0u) {
        local_max[simd_group_id] = maxval;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_group_id == 0u) {
        maxval = metal::simd_max(local_max[simd_lane_id]);
        if (simd_lane_id == 0u) {
            local_max[0] = maxval;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    maxval = local_max[0];

    float normalizer = 0.0f;
    QSA_PRAGMA_UNROLL
    for (int i = 0; i < N_READS; ++i) {
        const int j = base_j + i;
        float exp_x = (j < axis_size && j <= q_pos && maxval > -INFINITY)
            ? metal::fast::exp(ld[i] - maxval)
            : 0.0f;
        ld[i] = exp_x;
        normalizer += exp_x;
    }
    normalizer = metal::simd_sum(normalizer);
    if (simd_lane_id == 0u) {
        local_normalizer[simd_group_id] = normalizer;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_group_id == 0u) {
        normalizer = metal::simd_sum(local_normalizer[simd_lane_id]);
        if (simd_lane_id == 0u) {
            local_normalizer[0] = normalizer;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_norm = (local_normalizer[0] > 0.0f) ? (1.0f / local_normalizer[0]) : 0.0f;

    device T* o = out + size_t(row_id) * size_t(axis_size) + size_t(lid * N_READS);
    if (base_j + N_READS <= axis_size) {
        QSA_PRAGMA_UNROLL
        for (int i = 0; i < N_READS; ++i) {
            o[i] = static_cast<T>(ld[i] * inv_norm);
        }
    } else {
        QSA_PRAGMA_UNROLL
        for (int i = 0; i < N_READS; ++i) {
            if (base_j + i < axis_size) {
                o[i] = static_cast<T>(ld[i] * inv_norm);
            }
        }
    }
"""


@functools.lru_cache(maxsize=None)
def _get_causal_softmax_precise_kernel():
    return mx.fast.metal_kernel(
        name="coastline_qwen4_causal_softmax_precise",
        input_names=["inp", "params"],
        output_names=["out"],
        source=_CAUSAL_SOFTMAX_PRECISE_SRC,
        header=_QSA_IO_HEADER,
        ensure_row_contiguous=True,
    )


def qwen4_causal_softmax_prefill_sdpa(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    scale: float,
    query_block_size: int = 128,
    *,
    past_len: Optional[int] = None,
) -> mx.array:
    """Blockwise dense causal SDPA with single-launch fused causal-mask + FP32 softmax.

    Splits `q` (`[B, H_q, L_q, D]`) into blocks of `query_block_size` (default `128`),
    slicing `k, v` (`[B, H_kv, kL, D]`) to `visible_end = past_len + q_off + q_cnt`
    (cutting triangular FLOPs by ~37.5% and bounding score RAM 4x). Each block runs:
      `scores = matmul(q_blk * scale, k_vis^T)`
      -> `coastline_qwen4_causal_softmax_precise` (`N_READS=4`, up to 1024 threads, 256 B TG SRAM)
      -> `matmul(probs, v_vis)`.

    Handles both `past_len == 0` and `past_len > 0` (`past_len` defaults to `kL - L_q`).
    Blocks with `visible_end > 4096` or when `COASTLINE_QWEN4_CAUSAL_SOFTMAX_PREFILL=0`
    fall back cleanly to `mx.fast.scaled_dot_product_attention(..., mask="causal")`.
    """
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        raise ValueError(
            f"qwen4_causal_softmax_prefill_sdpa expects 4D q/k/v, got {q.shape}, {k.shape}, {v.shape}"
        )
    b, h_q, l_q, d = (int(s) for s in q.shape)
    bk, h_kv, k_len, dk = (int(s) for s in k.shape)
    if bk != b or tuple(int(s) for s in v.shape) != (b, h_kv, k_len, d) or dk != d:
        raise ValueError(f"Mismatched q/k/v shapes: q={q.shape}, k={k.shape}, v={v.shape}")
    if h_kv <= 0 or h_q % h_kv != 0:
        raise ValueError(f"Expected h_q divisible by h_kv, got h_q={h_q}, h_kv={h_kv}")

    eff_past = (k_len - l_q) if past_len is None else int(past_len)
    if eff_past < 0 or eff_past + l_q > k_len:
        raise ValueError(f"Invalid past_len={eff_past} for L_q={l_q}, kL={k_len}")
    if l_q == 0:
        return mx.zeros((b, h_q, 0, d), dtype=q.dtype)

    if not qwen4_causal_softmax_prefill_enabled():
        k_use = k[:, :, : eff_past + l_q, :] if eff_past + l_q < k_len else k
        v_use = v[:, :, : eff_past + l_q, :] if eff_past + l_q < k_len else v
        mask_arg = "causal" if l_q > 1 else None
        return mx.fast.scaled_dot_product_attention(q, k_use, v_use, scale=scale, mask=mask_arg)

    q_blk_sz = max(1, int(query_block_size))
    repeats = h_q // h_kv
    scale_t = mx.array(scale, dtype=q.dtype)
    sm_kernel = _get_causal_softmax_precise_kernel()

    parts: List[mx.array] = []
    for q_off in range(0, l_q, q_blk_sz):
        q_cnt = min(q_blk_sz, l_q - q_off)
        vis_end = eff_past + q_off + q_cnt
        q_blk = q[:, :, q_off : q_off + q_cnt, :]
        k_vis = k[:, :, :vis_end, :]
        v_vis = v[:, :, :vis_end, :]

        if vis_end > 4096 or q.dtype not in (mx.bfloat16, mx.float16, mx.float32):
            parts.append(
                mx.fast.scaled_dot_product_attention(
                    q_blk, k_vis, v_vis, scale=scale, mask="causal" if q_cnt > 1 else None
                )
            )
            continue

        q_scaled = q_blk * scale_t
        if repeats > 1:
            q_m = q_scaled.reshape(b, h_kv, repeats, q_cnt, d)
            k_m = k_vis[:, :, None, :, :]
            v_m = v_vis[:, :, None, :, :]
        else:
            q_m, k_m, v_m = q_scaled, k_vis, v_vis

        scores = mx.matmul(q_m, k_m.swapaxes(-1, -2))
        rows = b * h_q * q_cnt
        simds = max(1, ((vis_end + 3) // 4 + 31) // 32)
        tg_threads = simds * 32
        probs = sm_kernel(
            inputs=[scores, _get_i32_params(q_cnt, vis_end)],
            template=[("T", scores.dtype)],
            output_shapes=[scores.shape],
            output_dtypes=[scores.dtype],
            grid=(tg_threads, rows, 1),
            threadgroup=(tg_threads, 1, 1),
        )[0]
        out_blk = mx.matmul(probs, v_m)
        if repeats > 1:
            out_blk = out_blk.reshape(b, h_q, q_cnt, d)
        parts.append(out_blk)

    return parts[0] if len(parts) == 1 else mx.concatenate(parts, axis=2)


# ==============================================================================
# 2. Wave 4.1: Fast 0-TG-SRAM QSA Indexer Query RMSNorm + Partial NeoX RoPE
# ==============================================================================

_INDEX_QUERY_NORM_ROPE_SRC = r"""
    constexpr int N_READS = 4;
    constexpr int D = 128;
    constexpr int HALF = (ROT > 0) ? (ROT / 2) : 1;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint row = threadgroup_position_in_grid.y * 4u + sg;

    const uint B = uint(x_shape[0]);
    const uint L = uint(x_shape[1]);
    const uint H = uint(x_shape[2]);
    const uint total_rows = B * L * H;
    if (row >= total_rows) return;

    const uint bl = row / H;
    const uint l = bl % L;

    // Precompute RoPE angles before loads to hide SFU latency behind DRAM reads.
    float cs[N_READS];
    float sn[N_READS];
    if (ROT > 0) {
        const float pos_f = float(offset + int(l));
        const float log2_theta = log2_theta_buf[0];
        const float inv_half = 1.0f / float(HALF);
        QSA_PRAGMA_UNROLL
        for (int i = 0; i < N_READS; ++i) {
            const int d = int(lane) * N_READS + i;
            if (d < ROT) {
                const int f = (d < HALF) ? d : (d - HALF);
                const float dd = float(f) * inv_half;
                const float angle = pos_f * metal::precise::exp2(-dd * log2_theta);
                cs[i] = metal::fast::cos(angle);
                sn[i] = metal::fast::sin(angle);
            } else {
                cs[i] = 1.0f;
                sn[i] = 0.0f;
            }
        }
    }

    float values[N_READS];
    float w_vals[N_READS];
    const device T* xp = x + size_t(row) * size_t(D) + size_t(lane) * size_t(N_READS);
    const device TW* wp = w + size_t(lane) * size_t(N_READS);
    qsa_load4_f32<T>(xp, values);
    qsa_load4_f32<TW>(wp, w_vals);

    float local_sq = 0.0f;
    QSA_PRAGMA_UNROLL
    for (int i = 0; i < N_READS; ++i) {
        local_sq = metal::fma(values[i], values[i], local_sq);
    }
    const float sum_sq = metal::simd_sum(local_sq);
    const float inv = metal::precise::rsqrt(sum_sq * (1.0f / float(D)) + eps_buf[0]);

    // Round RMSNorm output to T before RoPE to match `self.idx_q_norm(x)` -> `mx.fast.rope`.
    float norm_f[N_READS];
    QSA_PRAGMA_UNROLL
    for (int i = 0; i < N_READS; ++i) {
        const float wscale = (ZERO_CENTERED == 1) ? (1.0f + w_vals[i]) : w_vals[i];
        norm_f[i] = float(static_cast<T>((values[i] * inv) * wscale));
    }

    float out_f[N_READS];
    if (ROT > 0) {
        constexpr ushort xor_mask = ushort(HALF / N_READS);
        QSA_PRAGMA_UNROLL
        for (int i = 0; i < N_READS; ++i) {
            const int d = int(lane) * N_READS + i;
            const float val = norm_f[i];
            const float partner = metal::simd_shuffle_xor(val, xor_mask);
            if (d < HALF) {
                out_f[i] = metal::fma(val, cs[i], -partner * sn[i]);
            } else if (d < ROT) {
                out_f[i] = metal::fma(val, cs[i], partner * sn[i]);
            } else {
                out_f[i] = val;
            }
        }
    } else {
        QSA_PRAGMA_UNROLL
        for (int i = 0; i < N_READS; ++i) {
            out_f[i] = norm_f[i];
        }
    }

    device T* yp = y + size_t(row) * size_t(D) + size_t(lane) * size_t(N_READS);
    qsa_store4_f32<T>(yp, out_f);
"""


@functools.lru_cache(maxsize=None)
def _get_index_query_norm_rope_kernel():
    return mx.fast.metal_kernel(
        name="coastline_qwen4_index_query_norm_rope_fast",
        input_names=["x", "w", "eps_buf", "log2_theta_buf", "offset"],
        output_names=["y"],
        source=_INDEX_QUERY_NORM_ROPE_SRC,
        header=_QSA_IO_HEADER,
        ensure_row_contiguous=True,
    )


def qwen4_qsa_index_query_norm_rope(
    idx_q_raw: mx.array,
    q_norm_w: mx.array,
    offset: Union[int, mx.array],
    rotary_dim: int = 64,
    rope_theta: float = 10_000_000.0,
    eps: float = 1e-6,
    *,
    zero_centered: bool = False,
) -> mx.array:
    """Fused QSA indexer query RMSNorm + partial NeoX RoPE (`0 B` TG SRAM, `0` barriers, `4 SGs/TG`).

    NOTE on `q_norm_w`:
      In `coastline_mlx.qwen4.model.Qwen4Attention`, `self.idx_q_norm` is a
      `Qwen4ZeroCenteredRMSNorm` whose stored parameter is `self.idx_q_norm.weight_plus_1`
      (`1.0 + raw_weight`, FP32). Therefore `zero_centered` defaults to `False`, multiplying
      `q_norm_w * (x * inv_rms)` directly (matching `fused_qknorm_rope_decode`/`multi`).
      Pass `zero_centered=True` only when supplying raw un-shifted zero-centered weights.

    Args:
      idx_q_raw: `[B, L, H, D]` or `[B, L, H * D]` raw indexer query projection (`H=4, D=128`).
      q_norm_w:  `[D]` norm weight (`self.idx_q_norm.weight_plus_1` when `zero_centered=False`).
      offset:    Starting sequence position (`int` or scalar `int32` `mx.array`).
      rotary_dim: Partial NeoX RoPE width (default `64`).
      rope_theta: RoPE base frequency (default `10_000_000.0`).
      eps:       RMSNorm epsilon (default `1e-6`).
      zero_centered: If True, adds `1.0` to `q_norm_w` inside the kernel.

    Returns:
      `[B, L, H, D]` (`idx_q_raw.dtype`), ready for `qwen4_qsa_indexer_select`.
    """
    if q_norm_w.ndim != 1:
        raise ValueError(f"q_norm_w must be 1D [D], got {q_norm_w.shape}")
    d = int(q_norm_w.shape[0])
    if idx_q_raw.ndim == 4:
        b, l_len, h, d_in = (int(s) for s in idx_q_raw.shape)
        if d_in != d:
            raise ValueError(f"idx_q_raw last dim {d_in} != q_norm_w dim {d}")
        x_4d = idx_q_raw
    elif idx_q_raw.ndim == 3:
        b, l_len, flat = (int(s) for s in idx_q_raw.shape)
        if flat % d != 0:
            raise ValueError(f"idx_q_raw last dim {flat} not divisible by D={d}")
        h = flat // d
        x_4d = idx_q_raw.reshape(b, l_len, h, d)
    else:
        raise ValueError(f"idx_q_raw must be 3D or 4D, got {idx_q_raw.shape}")

    if b == 0 or l_len == 0:
        return mx.zeros((b, l_len, h, d), dtype=idx_q_raw.dtype)

    rot = int(rotary_dim)
    if (
        not qwen4_qsa_fast_indexer_enabled()
        or d != 128
        or rot not in (0, 8, 16, 32, 64, 128)
        or x_4d.dtype not in (mx.bfloat16, mx.float16, mx.float32)
    ):
        w_eff = (1.0 + q_norm_w.astype(mx.float32)) if zero_centered else q_norm_w.astype(mx.float32)
        normed = mx.fast.rms_norm(x_4d.astype(mx.float32), w_eff, float(eps)).astype(x_4d.dtype)
        if rot == 0:
            return normed
        off_i = _offset_to_int(offset)
        rot_t = mx.fast.rope(
            normed.transpose(0, 2, 1, 3),
            dims=rot,
            traditional=False,
            base=float(rope_theta),
            scale=1.0,
            offset=off_i,
        )
        return rot_t.transpose(0, 2, 1, 3)

    off_arg = _offset_to_i32_scalar(offset)
    log2_theta = math.log2(float(rope_theta)) if rot > 0 else 0.0
    total_rows = b * l_len * h
    n_tgs = (total_rows + 3) // 4
    kernel = _get_index_query_norm_rope_kernel()
    return kernel(
        inputs=[
            x_4d,
            q_norm_w,
            _get_f32_buf(float(eps)),
            _get_f32_buf(log2_theta),
            off_arg,
        ],
        template=[
            ("T", x_4d.dtype),
            ("TW", q_norm_w.dtype),
            ("ROT", rot),
            ("ZERO_CENTERED", 1 if zero_centered else 0),
        ],
        output_shapes=[(b, l_len, h, d)],
        output_dtypes=[x_4d.dtype],
        grid=(32, n_tgs * 4, 1),
        threadgroup=(32, 4, 1),
    )[0]


# ==============================================================================
# 2B. K6 Fused Aligned QSA Block Pooling + RMSNorm + NeoX RoPE (`0 B` TG SRAM)
# ==============================================================================

_QSA_POOL_ALIGNED_SRC = r"""
    const uint flat_blk = threadgroup_position_in_grid.y * 4u + simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint n_blk = uint(params[0]);
    const uint comp = uint(params[1]);
    const uint raw_toks = uint(params[2]);
    const uint total_blks = uint(params[3]);
    if (flat_blk >= total_blks) return;

    const uint b_idx = flat_blk / n_blk;
    const uint blk = flat_blk % n_blk;
    const size_t base = (size_t(b_idx) * size_t(raw_toks) + size_t(blk) * size_t(comp)) * 128u;

    float m0 = 0.0f, m1 = 0.0f, m2 = 0.0f, m3 = 0.0f;
    for (uint t = 0u; t < comp; ++t) {
        const device T* rk = raw_keys + base + size_t(t) * 128u;
        m0 += float(rk[lane]);
        m1 += float(rk[lane + 32u]);
        m2 += float(rk[lane + 64u]);
        m3 += float(rk[lane + 96u]);
    }
    const float inv_c = 1.0f / float(comp);
    float y0 = float(static_cast<T>(m0 * inv_c));
    float y1 = float(static_cast<T>(m1 * inv_c));
    float y2 = float(static_cast<T>(m2 * inv_c));
    float y3 = float(static_cast<T>(m3 * inv_c));

    const float ss = metal::simd_sum(y0 * y0 + y1 * y1 + y2 * y2 + y3 * y3);
    const float inv_rms = metal::precise::rsqrt(ss * (1.0f / 128.0f) + eps_buf[0]);
    const float w0 = (ZERO_CENTERED == 1) ? (1.0f + float(k_ln[lane])) : float(k_ln[lane]);
    const float w1 = (ZERO_CENTERED == 1) ? (1.0f + float(k_ln[lane + 32u])) : float(k_ln[lane + 32u]);
    const float w2 = (ZERO_CENTERED == 1) ? (1.0f + float(k_ln[lane + 64u])) : float(k_ln[lane + 64u]);
    const float w3 = (ZERO_CENTERED == 1) ? (1.0f + float(k_ln[lane + 96u])) : float(k_ln[lane + 96u]);
    y0 = float(static_cast<T>((y0 * inv_rms) * w0));
    y1 = float(static_cast<T>((y1 * inv_rms) * w1));
    y2 = float(static_cast<T>((y2 * inv_rms) * w2));
    y3 = float(static_cast<T>((y3 * inv_rms) * w3));

    device T* dst = out + (size_t(b_idx) * size_t(n_blk) + size_t(blk)) * 128u;
    if (ROT == 64) {
        const float pos = float(blk_off + int(blk)) * float(comp);
        const float inv_freq = metal::precise::exp2(float(lane) * neg_log2_step_buf[0]);
        const float angle = pos * inv_freq;
        const float c = metal::precise::cos(angle);
        const float s = metal::precise::sin(angle);
        dst[lane] = static_cast<T>(y0 * c - y1 * s);
        dst[lane + 32u] = static_cast<T>(y0 * s + y1 * c);
        dst[lane + 64u] = static_cast<T>(y2);
        dst[lane + 96u] = static_cast<T>(y3);
    } else {
        dst[lane] = static_cast<T>(y0);
        dst[lane + 32u] = static_cast<T>(y1);
        dst[lane + 64u] = static_cast<T>(y2);
        dst[lane + 96u] = static_cast<T>(y3);
    }
"""


@functools.lru_cache(maxsize=None)
def _get_qsa_pool_aligned_kernel():
    return mx.fast.metal_kernel(
        name="coastline_qwen4_qsa_pool_aligned_128",
        input_names=["raw_keys", "k_ln", "params", "neg_log2_step_buf", "eps_buf", "blk_off"],
        output_names=["out"],
        source=_QSA_POOL_ALIGNED_SRC,
        header=_QSA_IO_HEADER,
        ensure_row_contiguous=True,
    )


def qwen4_qsa_pool_aligned(
    raw_keys: mx.array,
    k_norm_w: mx.array,
    block_offset: Union[int, mx.array] = 0,
    compress_ratio: int = 4,
    rotary_dim: int = 64,
    rope_theta: float = 10_000_000.0,
    eps: float = 1e-6,
    *,
    zero_centered: bool = False,
) -> mx.array:
    """1-launch fused QSA aligned block pooling + RMSNorm + NeoX RoPE (`TG=128`, `0 B` TG SRAM).

    Ports `oxil_qsa_pool_aligned_128`, replacing `reshape(4) -> mean(f32) -> idx_k_norm ->
    mx.fast.rope(scale=compress_ratio, offset=block_offset)` with a single 4-SG/TG zero-barrier
    Metal kernel.

    NOTE on `k_norm_w`:
      Matches `qwen4_qsa_index_query_norm_rope`: `zero_centered` defaults to `False` so
      `Qwen4Attention` passes `self.idx_k_norm.weight_plus_1` (`1.0 + raw_weight`, FP32).
      Pass `zero_centered=True` when supplying raw un-shifted zero-centered weights.

    Args:
      raw_keys:       `[B, N_tok, 128]` raw indexer keys (BF16/FP16/FP32). Any trailing
                      `N_tok % compress_ratio` tokens are ignored (`n_blocks = N_tok // compress_ratio`).
      k_norm_w:       `[128]` norm weight (`self.idx_k_norm.weight_plus_1` when `zero_centered=False`).
      block_offset:   Starting block index for RoPE (`int` or scalar `int32` `mx.array`, default `0`).
      compress_ratio: Tokens per compressed block (default `4`).
      rotary_dim:     Partial NeoX RoPE width (default `64`; `0` disables RoPE).
      rope_theta:     RoPE base frequency (default `10_000_000.0`).
      eps:            RMSNorm epsilon (default `1e-6`).
      zero_centered:  If True, adds `1.0` to `k_norm_w` inside the kernel.

    Returns:
      `[B, N_tok // compress_ratio, 128]` (`raw_keys.dtype`).
    """
    if raw_keys.ndim != 3:
        raise ValueError(f"qwen4_qsa_pool_aligned expects 3D raw_keys [B, N_tok, D], got {raw_keys.shape}")
    if k_norm_w.ndim != 1:
        raise ValueError(f"qwen4_qsa_pool_aligned expects 1D k_norm_w [D], got {k_norm_w.shape}")
    b, raw_toks, d = (int(s) for s in raw_keys.shape)
    if int(k_norm_w.shape[0]) != d:
        raise ValueError(f"raw_keys last dim {d} != k_norm_w dim {int(k_norm_w.shape[0])}")
    comp = int(compress_ratio)
    if comp < 1:
        raise ValueError(f"compress_ratio must be >= 1, got {comp}")

    n_blocks = raw_toks // comp
    if b == 0 or n_blocks == 0:
        return mx.zeros((b, n_blocks, d), dtype=raw_keys.dtype)

    rot = int(rotary_dim)
    if (
        not qwen4_qsa_fast_indexer_enabled()
        or d != 128
        or rot not in (0, 64)
        or raw_keys.dtype not in (mx.bfloat16, mx.float16, mx.float32)
    ):
        blk_k = raw_keys[:, : n_blocks * comp, :].reshape(b, n_blocks, comp, d)
        pooled = mx.mean(blk_k.astype(mx.float32), axis=2).astype(raw_keys.dtype)
        w_eff = (1.0 + k_norm_w.astype(mx.float32)) if zero_centered else k_norm_w.astype(mx.float32)
        pooled = mx.fast.rms_norm(pooled.astype(mx.float32), w_eff, float(eps)).astype(raw_keys.dtype)
        if rot == 0:
            return pooled
        off_i = _offset_to_int(block_offset)
        return mx.fast.rope(
            pooled[:, None, :, :],
            dims=rot,
            traditional=False,
            base=float(rope_theta),
            scale=float(comp),
            offset=off_i,
        )[:, 0, :, :]

    off_arg = _offset_to_i32_scalar(block_offset)
    neg_log2_step = -math.log2(float(rope_theta)) / 32.0 if rot > 0 else 0.0
    total_blks = b * n_blocks
    n_tgs = (total_blks + 3) // 4
    kernel = _get_qsa_pool_aligned_kernel()
    return kernel(
        inputs=[
            raw_keys,
            k_norm_w,
            _get_i32_params(n_blocks, comp, raw_toks, total_blks),
            _get_f32_buf(neg_log2_step),
            _get_f32_buf(float(eps)),
            off_arg,
        ],
        template=[
            ("T", raw_keys.dtype),
            ("TW", k_norm_w.dtype),
            ("ROT", rot),
            ("ZERO_CENTERED", 1 if zero_centered else 0),
        ],
        output_shapes=[(b, n_blocks, d)],
        output_dtypes=[raw_keys.dtype],
        grid=(32, n_tgs * 4, 1),
        threadgroup=(32, 4, 1),
    )[0]


# ==============================================================================
# 3. Wave 4.1: 2-Launch Exact QSA Indexer Scorer + Ascending Radix Top-K
# ==============================================================================

# Launch 1S (M <= 2, decode / MTP-2): 4 SGs/TG (128 threads), 16 blocks/TG (4 blocks/SG),
# 1-2 KB SRAM for `q_s[MAX_M][4][128]`, 0 inner barriers, 4-block ILP (ports `oxil_q4_qsa_score_blocks`).
_INDEXER_SCORE_SCALAR_M12_SRC = r"""
    constexpr int H = 4;
    constexpr int D = 128;
    constexpr float kInvSqrtD = 0.08838834764831845f;
    const float kSentinel = qsa_neg_flt_max();

    const uint tid = thread_position_in_threadgroup.x;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint tile_n = threadgroup_position_in_grid.x;
    const uint b_idx = threadgroup_position_in_grid.y;

    const int M = int(queries_shape[1]);
    const int N = int(pooled_shape[1]);
    const int tiles_n = (N + 15) / 16;
    if (int(tile_n) >= tiles_n || tid >= 128u) return;

    const int mask_off = params[0];
    const int comp = params[1];
    const device T* q_batch = queries + size_t(b_idx) * size_t(M) * size_t(H * D);
    const device T* k_batch = pooled + size_t(b_idx) * size_t(N) * size_t(D);
    device float* s_batch = scores + size_t(b_idx) * size_t(M) * size_t(N);

    // 1.0 KB (M=1) / 2.0 KB (M=2) on BF16/FP16; 2.0 KB / 4.0 KB on FP32.
    threadgroup T q_s[MAX_M * H * D];
    const uint total_v4 = uint(M * H * 32);
    for (uint idx = tid; idx < total_v4; idx += 128u) {
        const device T* qp = q_batch + size_t(idx) * 4u;
        threadgroup T* dst = q_s + size_t(idx) * 4u;
        dst[0] = qp[0];
        dst[1] = qp[1];
        dst[2] = qp[2];
        dst[3] = qp[3];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint b0 = tile_n * 16u + sg * 4u;
    if (int(b0) >= N) return;
    const int complete_max = (mask_off + M) / comp;

    bool v[4];
    float4 kv[4];
    bool any_v = false;
    QSA_PRAGMA_UNROLL
    for (uint j = 0u; j < 4u; ++j) {
        const int blk = int(b0 + j);
        v[j] = (blk < N && blk < complete_max);
        if (v[j]) {
            float tmp_k[4];
            qsa_load4_f32<T>(k_batch + size_t(blk) * 128u + size_t(lane) * 4u, tmp_k);
            kv[j] = float4(tmp_k[0], tmp_k[1], tmp_k[2], tmp_k[3]);
            any_v = true;
        } else {
            kv[j] = float4(0.0f);
            if (blk < N && lane == 0u) {
                for (int qi = 0; qi < M; ++qi) {
                    s_batch[size_t(qi) * size_t(N) + size_t(blk)] = kSentinel;
                }
            }
        }
    }
    if (!any_v) return;

    for (int qi = 0; qi < M; ++qi) {
        const int complete = (mask_off + qi + 1) / comp;
        float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
        QSA_PRAGMA_UNROLL
        for (int h = 0; h < H; ++h) {
            const threadgroup T* qp = q_s + (qi * H + h) * D + int(lane) * 4;
            const float4 qf = float4(float(qp[0]), float(qp[1]), float(qp[2]), float(qp[3]));
            const float d0 = metal::simd_sum(metal::dot(qf, kv[0]));
            const float d1 = metal::simd_sum(metal::dot(qf, kv[1]));
            const float d2 = metal::simd_sum(metal::dot(qf, kv[2]));
            const float d3 = metal::simd_sum(metal::dot(qf, kv[3]));
            if (d0 > 0.0f) t0 += d0;
            if (d1 > 0.0f) t1 += d1;
            if (d2 > 0.0f) t2 += d2;
            if (d3 > 0.0f) t3 += d3;
        }
        if (lane == 0u) {
            const float ts[4] = {t0, t1, t2, t3};
            QSA_PRAGMA_UNROLL
            for (uint j = 0u; j < 4u; ++j) {
                if (v[j]) {
                    const int blk = int(b0 + j);
                    s_batch[size_t(qi) * size_t(N) + size_t(blk)] =
                        (blk < complete) ? (ts[j] * kInvSqrtD) : kSentinel;
                }
            }
        }
    }
"""

# Launch 1A (M <= 8, decode & verify): 2 SGs/TG (64 threads), 8-row MMA strip,
# DK=32 -> 7.5 KB TG SRAM (BF16/FP16) / 15.0 KB (FP32). Stages `pooled_k` once
# across all 4 heads and reads `idx_q` directly in `[B, M, 4, 128]` layout (zero transpose!).
_INDEXER_SCORE_NARROW_SRC = r"""
    constexpr int BN = 64;
    constexpr int H = 4;
    constexpr int D = 128;
    constexpr int LDA = DK + 8;
    constexpr int LDB = DK + 8;
    constexpr int AS_U4 = (H * 8 * LDA * int(sizeof(T)) + 15) / 16;
    constexpr int BS_U4 = (BN * LDB * int(sizeof(T)) + 15) / 16;
    constexpr float kInvSqrtD = 0.08838834764831845f;
    const float kSentinel = qsa_neg_flt_max();

    const uint tid = thread_position_in_threadgroup.x;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint tile_n = threadgroup_position_in_grid.x;
    const uint b_idx = threadgroup_position_in_grid.y;

    const int M = int(queries_shape[1]);
    const int N = int(pooled_shape[1]);
    const int tiles_n = (N + BN - 1) / BN;
    if (int(tile_n) >= tiles_n || tid >= 64u) return;

    const int mask_off = params[0];
    const int comp = params[1];
    const int c_col = int(tile_n) * BN;
    const int sg_n = int(sg) * 32;

    const device T* q_batch = queries + size_t(b_idx) * size_t(M) * size_t(H * D);
    const device T* k_batch = pooled + size_t(b_idx) * size_t(N) * size_t(D);
    device float* s_batch = scores + size_t(b_idx) * size_t(M) * size_t(N);

    threadgroup uint4 Bs_u4[BS_U4];
    threadgroup uint4 As_u4[AS_U4];
    threadgroup T* Bs = reinterpret_cast<threadgroup T*>(Bs_u4);
    threadgroup T* As = reinterpret_cast<threadgroup T*>(As_u4);

    using Frag = QsaBaseMMAFrag<float>;
    QsaMMATile<float, 1, 4> Ctile[H];
    QSA_PRAGMA_UNROLL
    for (int h = 0; h < H; ++h) {
        Ctile[h].clear();
    }
    const short2 coord = Frag::get_coord(ushort(lane));

    for (int d0 = 0; d0 < D; d0 += DK) {
        // Stage As[H * 8, DK] directly from [M, 4, 128] without transpose.
        for (int p = int(tid); p < H * 8 * (DK / 8); p += 64) {
            const int row_h = p / (DK / 8);
            const int d8 = (p - row_h * (DK / 8)) * 8;
            const int h = row_h / 8;
            const int r = row_h - h * 8;
            threadgroup T* dst = As + row_h * LDA + d8;
            if (r < M) {
                qsa_copy8_dev_to_tg<T>(
                    q_batch + (size_t(r) * size_t(H) + size_t(h)) * size_t(D) + size_t(d0 + d8),
                    dst);
            } else {
                qsa_zero8_tg<T>(dst);
            }
        }
        // Stage Bs[BN, DK] ONCE for all 4 heads.
        for (int p = int(tid); p < BN * (DK / 8); p += 64) {
            const int r = p / (DK / 8);
            const int d8 = (p - r * (DK / 8)) * 8;
            const int gn = c_col + r;
            threadgroup T* dst = Bs + r * LDB + d8;
            if (gn < N) {
                qsa_copy8_dev_to_tg<T>(
                    k_batch + size_t(gn) * size_t(D) + size_t(d0 + d8),
                    dst);
            } else {
                qsa_zero8_tg<T>(dst);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        QSA_PRAGMA_UNROLL
        for (int h = 0; h < H; ++h) {
            QSA_PRAGMA_UNROLL
            for (int d = 0; d < DK; d += 8) {
                QsaMMATile<float, 1, 1> Atile;
                QsaMMATile<float, 1, 4> Btile;
                Atile.template load<T, 1, 1, LDA, 1>(
                    &As[(h * 8 + coord.y) * LDA + d + coord.x]);
                Btile.template load<T, 1, 1, 1, LDB>(
                    &Bs[(sg_n + coord.x) * LDB + d + coord.y]);
                qsa_tile_matmad<float, 1, 4, 1>(Ctile[h], Atile, Btile, Ctile[h]);
            }
        }
        if (d0 + DK < D) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    QsaMMATile<float, 1, 4> Acc;
    Acc.clear();
    QSA_PRAGMA_UNROLL
    for (int h = 0; h < H; ++h) {
        QSA_PRAGMA_UNROLL
        for (int t = 0; t < 8; ++t) {
            Acc.elems()[t] += metal::max(Ctile[h].elems()[t], 0.0f);
        }
    }

    const int row = int(coord.y);
    const short sn = coord.x;
    const int complete_blks = (mask_off + row + 1) / comp;
    QSA_PRAGMA_UNROLL
    for (int j = 0; j < 4; ++j) {
        const thread auto& frag = Acc.frag_at(0, j);
        QSA_PRAGMA_UNROLL
        for (int e = 0; e < 2; ++e) {
            const int col = c_col + sg_n + j * 8 + int(sn) + e;
            if (row < M && col < N) {
                s_batch[size_t(row) * size_t(N) + size_t(col)] =
                    (col >= complete_blks) ? kSentinel : (frag[e] * kInvSqrtD);
            }
        }
    }
"""

# Launch 1B (M > 8, prefill): 4 SGs/TG (128 threads), BM=32 x BN=64 tile,
# DK=64 (BF16/FP16 -> 13.5 KB <= 14 KB on G13!) / DK=32 (FP32 -> 15.0 KB).
# Stages `pooled_k` tile Bs ONCE across all 4 heads and holds `Ctile[4]` in registers.
_INDEXER_SCORE_STAGED_SRC = r"""
    constexpr int BM = 32;
    constexpr int BN = 64;
    constexpr int H = 4;
    constexpr int D = 128;
    constexpr int LDA = DK + 8;
    constexpr int LDB = DK + 8;
    constexpr int AS_U4 = (BM * LDA * int(sizeof(T)) + 15) / 16;
    constexpr int BS_U4 = (BN * LDB * int(sizeof(T)) + 15) / 16;
    constexpr float kInvSqrtD = 0.08838834764831845f;
    const float kSentinel = qsa_neg_flt_max();

    const uint tid = thread_position_in_threadgroup.x;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint tile_n = threadgroup_position_in_grid.x;
    const uint tile_m = threadgroup_position_in_grid.y;
    const uint b_idx = threadgroup_position_in_grid.z;

    const int M = int(queries_shape[1]);
    const int N = int(pooled_shape[1]);
    const int tiles_n = (N + BN - 1) / BN;
    const int tiles_m = (M + BM - 1) / BM;
    if (int(tile_n) >= tiles_n || int(tile_m) >= tiles_m || tid >= 128u) return;

    const int mask_off = params[0];
    const int comp = params[1];
    const int c_row = int(tile_m) * BM;
    const int c_col = int(tile_n) * BN;
    const int sg_m = int(sg / 2u) * 16;
    const int sg_n = int(sg % 2u) * 32;

    const device T* q_batch = queries + size_t(b_idx) * size_t(M) * size_t(H * D);
    const device T* k_batch = pooled + size_t(b_idx) * size_t(N) * size_t(D);
    device float* s_batch = scores + size_t(b_idx) * size_t(M) * size_t(N);

    threadgroup uint4 Bs_u4[BS_U4];
    threadgroup uint4 As_u4[AS_U4];
    threadgroup T* Bs = reinterpret_cast<threadgroup T*>(Bs_u4);
    threadgroup T* As = reinterpret_cast<threadgroup T*>(As_u4);

    using Frag = QsaBaseMMAFrag<float>;
    QsaMMATile<float, 2, 4> Ctile[H];
    QSA_PRAGMA_UNROLL
    for (int h = 0; h < H; ++h) {
        Ctile[h].clear();
    }
    const short2 coord = Frag::get_coord(ushort(lane));

    for (int d0 = 0; d0 < D; d0 += DK) {
        if (d0 > 0) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        // Stage Bs[BN, DK] ONCE for all 4 heads in this d0 chunk.
        for (int p = int(tid); p < BN * (DK / 8); p += 128) {
            const int r = p / (DK / 8);
            const int d8 = (p - r * (DK / 8)) * 8;
            const int gn = c_col + r;
            threadgroup T* dst = Bs + r * LDB + d8;
            if (gn < N) {
                qsa_copy8_dev_to_tg<T>(
                    k_batch + size_t(gn) * size_t(D) + size_t(d0 + d8),
                    dst);
            } else {
                qsa_zero8_tg<T>(dst);
            }
        }

        QSA_PRAGMA_UNROLL
        for (int h = 0; h < H; ++h) {
            if (h > 0) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            for (int p = int(tid); p < BM * (DK / 8); p += 128) {
                const int r = p / (DK / 8);
                const int d8 = (p - r * (DK / 8)) * 8;
                const int gr = c_row + r;
                threadgroup T* dst = As + r * LDA + d8;
                if (gr < M) {
                    qsa_copy8_dev_to_tg<T>(
                        q_batch + (size_t(gr) * size_t(H) + size_t(h)) * size_t(D) + size_t(d0 + d8),
                        dst);
                } else {
                    qsa_zero8_tg<T>(dst);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            QSA_PRAGMA_UNROLL
            for (int kk = 0; kk < DK; kk += 8) {
                QsaMMATile<float, 2, 1> Atile;
                QsaMMATile<float, 1, 4> Btile;
                Atile.template load<T, 1, 1, LDA, 1>(
                    &As[(sg_m + coord.y) * LDA + kk + coord.x]);
                Btile.template load<T, 1, 1, 1, LDB>(
                    &Bs[(sg_n + coord.x) * LDB + kk + coord.y]);
                qsa_tile_matmad<float, 2, 4, 1>(Ctile[h], Atile, Btile, Ctile[h]);
            }
        }
    }

    QsaMMATile<float, 2, 4> Acc;
    Acc.clear();
    QSA_PRAGMA_UNROLL
    for (int h = 0; h < H; ++h) {
        QSA_PRAGMA_UNROLL
        for (int t = 0; t < 16; ++t) {
            Acc.elems()[t] += metal::max(Ctile[h].elems()[t], 0.0f);
        }
    }

    const short sm = coord.y;
    const short sn = coord.x;
    QSA_PRAGMA_UNROLL
    for (int i = 0; i < 2; ++i) {
        const int row = c_row + sg_m + i * 8 + int(sm);
        const int complete_blks = (mask_off + row + 1) / comp;
        QSA_PRAGMA_UNROLL
        for (int j = 0; j < 4; ++j) {
            const thread auto& frag = Acc.frag_at(i, j);
            QSA_PRAGMA_UNROLL
            for (int e = 0; e < 2; ++e) {
                const int col = c_col + sg_n + j * 8 + int(sn) + e;
                if (row < M && col < N) {
                    s_batch[size_t(row) * size_t(N) + size_t(col)] =
                        (col >= complete_blks) ? kSentinel : (frag[e] * kInvSqrtD);
                }
            }
        }
    }
"""

# Launch 2: 256-thread 4-pass 8-bit radix top-k (`1.1 KB` TG SRAM), coalesced histogram
# reads, SIMD suffix scan, emitting already-ascending int32 `[B, M, k_sel]` with `-1`
# sentinels for masked slots (`index >= complete_blks`).
_ASCENDING_TOPK_SRC = r"""
    constexpr int THREADS = 256;
    constexpr uint kSimdgroups = THREADS / 32;

    const uint tid = thread_position_in_threadgroup.x;
    const uint flat_row = threadgroup_position_in_grid.y;
    const uint topk = uint(params[0]);
    const int mask_off = params[1];
    const int comp = params[2];
    const uint M = uint(params[3]);
    const uint B = uint(scores_shape[0]);
    const uint K = uint(scores_shape[2]);
    if (flat_row >= B * M || tid >= uint(THREADS) || K < topk || topk == 0u) return;

    const int local_row = int(flat_row % M);
    const int complete_blks = (mask_off + local_row + 1) / comp;

    threadgroup atomic_uint hist[256];
    threadgroup uint state[2];
    threadgroup uint partial_a[kSimdgroups];
    threadgroup uint partial_b[kSimdgroups];

    if (tid == 0u) {
        state[0] = 0u;
        state[1] = 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint lane = tid & 31u;
    const uint simd = tid >> 5;
    const uint logical_tid = uint(THREADS - 1) - tid;
    const uint segment = (K + uint(THREADS) - 1u) / uint(THREADS);
    const uint start = logical_tid * segment;
    const uint stop = metal::min(start + segment, K);
    const uint count = (start < K) ? (stop - start) : 0u;
    const device float* row_scores = scores + size_t(flat_row) * size_t(K);

    for (int shift = 24; shift >= 0; shift -= 8) {
        atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint prefix = state[0];
        const uint greater_before = state[1];
        for (uint index = tid; index < K; index += uint(THREADS)) {
            const uint key = qwen4_ordered_key_32(row_scores[index]);
            const bool prefix_match = (shift == 24)
                || ((key >> uint(shift + 8)) == (prefix >> uint(shift + 8)));
            if (prefix_match) {
                atomic_fetch_add_explicit(
                    &hist[(key >> uint(shift)) & 255u], 1u, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // SIMD suffix scan from byte 255 down to 0: thread tid owns byte 255 - tid.
        const uint byte = 255u - tid;
        const uint bucket = atomic_load_explicit(&hist[byte], memory_order_relaxed);
        uint above = metal::simd_prefix_exclusive_sum(bucket);
        if (lane == 31u) {
            partial_a[simd] = above + bucket;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint s = 0u; s < simd; ++s) {
            above += partial_a[s];
        }
        if (greater_before + above < topk && greater_before + above + bucket >= topk) {
            state[0] = prefix | (byte << uint(shift));
            state[1] = greater_before + above;
        } else if (tid == uint(THREADS - 1) && greater_before + above + bucket < topk) {
            state[1] = greater_before + above + bucket;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint threshold = state[0];
    const uint greater_total = state[1];
    uint local_greater = 0u;
    uint local_ties = 0u;
    for (uint step = 0u; step < count; ++step) {
        const uint index = stop - 1u - step;
        const uint key = qwen4_ordered_key_32(row_scores[index]);
        local_greater += (key > threshold) ? 1u : 0u;
        local_ties += (key == threshold) ? 1u : 0u;
    }

    uint pre_ties = metal::simd_prefix_exclusive_sum(local_ties);
    if (lane == 31u) {
        partial_b[simd] = pre_ties + local_ties;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd == 0u) {
        const uint group_ties = (lane < kSimdgroups) ? partial_b[lane] : 0u;
        const uint group_pre_ties = metal::simd_prefix_exclusive_sum(group_ties);
        if (lane < kSimdgroups) {
            partial_b[lane] = group_pre_ties;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    pre_ties += partial_b[simd];

    const uint tie_budget = topk - greater_total;
    const uint selected_ties = (pre_ties >= tie_budget)
        ? 0u
        : metal::min(local_ties, tie_budget - pre_ties);
    const uint local_selected = local_greater + selected_ties;

    uint pre_selected = metal::simd_prefix_exclusive_sum(local_selected);
    if (lane == 31u) {
        partial_a[simd] = pre_selected + local_selected;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd == 0u) {
        const uint group_selected = (lane < kSimdgroups) ? partial_a[lane] : 0u;
        const uint group_pre_selected = metal::simd_prefix_exclusive_sum(group_selected);
        if (lane < kSimdgroups) {
            partial_a[lane] = group_pre_selected;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Winners arrive in strictly descending block index order; writing to slot
    // `topk - 1 - output_pos` yields ascending valid blocks followed by `-1` sentinels.
    uint output_pos = partial_a[simd] + pre_selected;
    uint ties_seen = pre_ties;
    device int* row_out = indices + size_t(flat_row) * size_t(topk);
    for (uint step = 0u; step < count; ++step) {
        const uint index = stop - 1u - step;
        const uint key = qwen4_ordered_key_32(row_scores[index]);
        bool selected = key > threshold;
        if (key == threshold) {
            selected = ties_seen < tie_budget;
            ties_seen++;
        }
        if (selected) {
            row_out[topk - 1u - output_pos] = (int(index) < complete_blks) ? int(index) : -1;
            output_pos++;
        }
    }
"""

# Launch 2B (K6): SRAM-aliased 2-pass 11-bit parallel-scan + 14-barrier 512-elem hybrid
# `simd_shuffle_xor` + SRAM bitonic Top-K (`k_sel <= 512`, `TG = 512` = 16 SGs).
# TG SRAM breakdown (<= 11 KB, < 16 KB 2-TG/core occupancy sweet spot on M1 Pro G13!):
#   - `shared_8k[2048]`: 8,192 B (Pass 1 `hist2k[2048]` -> aliased to `eq_idx[0..1023]` + `eq_key[1024..2047]`,
#     or reused as 256-bin histogram in the exact overflow path when `raw_eq_cnt > 1024`!)
#   - `gt_idx[512]`:     2,048 B
#   - `hist_sub[128]`:     512 B (holds `gt_cnt`/`eq_cnt` counters + in-SRAM 7-bit/6-bit sub-histogram)
#   - `sg_tot[16]` + `sg_base[16]` + `st[4]`: 144 B
#   => Total = 10,896 B (10.64 KB) vs oxil's 28.14 KB!
_BITONIC_TOPK_SRC = r"""
    constexpr uint TG = 512u;
    const uint tid = thread_position_in_threadgroup.x;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint flat_row = threadgroup_position_in_grid.y;

    const uint k_sel = uint(params[0]);
    const int mask_off = params[1];
    const int comp = params[2];
    const uint M = uint(params[3]);
    const uint B = uint(scores_shape[0]);
    const uint K = uint(scores_shape[2]);
    if (flat_row >= B * M || tid >= TG || k_sel == 0u || k_sel > 512u || K < k_sel) return;

    const int local_row = int(flat_row % M);
    const int complete_blks = (mask_off + local_row + 1) / comp;
    const uint active = (complete_blks <= 0) ? 0u : metal::min(uint(complete_blks), K);
    device int* out_row = indices + size_t(flat_row) * size_t(k_sel);

    if (active <= k_sel) {
        if (tid < k_sel) {
            out_row[tid] = (tid < active) ? int(tid) : -1;
        }
        return;
    }

    const device float* row_s = scores + size_t(flat_row) * size_t(K);

    // 10.64 KB total TG SRAM (< 16 KB G13 occupancy sweet spot):
    //   Pass 1: `shared_8k[0..2047]` = 11-bit histogram `hist2k[2048]`
    //   Pass 2 (`raw_eq_cnt <= 1024`): `shared_8k[0..1023]` = `eq_idx`, `shared_8k[1024..2047]` = `eq_key`
    //   Overflow (`raw_eq_cnt > 1024`): `shared_8k[0..255]` = exact 3-pass radix histogram
    threadgroup atomic_uint shared_8k[2048];
    threadgroup uint gt_idx[512];
    threadgroup atomic_uint hist_sub[128];
    threadgroup uint sg_tot[16];
    threadgroup uint sg_base[16];
    threadgroup uint st[4];

    // Pass 1 (DRAM pass #1): 11-bit (2048-bin) histogram over exact 32-bit `qwen4_ordered_key_32`.
    for (uint i = tid; i < 2048u; i += TG) {
        atomic_store_explicit(&shared_8k[i], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint e = tid; e < active; e += TG) {
        const uint k = qwen4_ordered_key_32(row_s[e]);
        atomic_fetch_add_explicit(&shared_8k[k >> 21u], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Parallel 16-SG descending prefix sum over 2048 bins (4 bins/thread across 512 threads).
    {
        const uint b0 = 2047u - tid * 4u;
        const uint c0 = atomic_load_explicit(&shared_8k[b0], memory_order_relaxed);
        const uint c1 = atomic_load_explicit(&shared_8k[b0 - 1u], memory_order_relaxed);
        const uint c2 = atomic_load_explicit(&shared_8k[b0 - 2u], memory_order_relaxed);
        const uint c3 = atomic_load_explicit(&shared_8k[b0 - 3u], memory_order_relaxed);
        const uint s = c0 + c1 + c2 + c3;
        const uint sg_pref = metal::simd_prefix_inclusive_sum(s);
        if (lane == 31u) sg_tot[sg] = sg_pref;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            const uint v = (lane < 16u) ? sg_tot[lane] : 0u;
            const uint ex = metal::simd_prefix_exclusive_sum(v);
            if (lane < 16u) sg_base[lane] = ex;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint before = sg_base[sg] + (sg_pref - s);
        if (before < k_sel && before + s >= k_sel) {
            const uint cs[4] = {c0, c1, c2, c3};
            uint acc = before;
            for (uint j = 0u; j < 4u; ++j) {
                if (acc + cs[j] >= k_sel) {
                    st[0] = b0 - j;
                    st[1] = acc;
                    st[2] = cs[j];
                    break;
                }
                acc += cs[j];
            }
        }
        if (tid == 0u) {
            atomic_store_explicit(&hist_sub[0], 0u, memory_order_relaxed);
            atomic_store_explicit(&hist_sub[1], 0u, memory_order_relaxed);
        }
    }
    // After this barrier, `shared_8k[0..2047]` (`hist2k`) is 100% dead and safely aliased!
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint hi_bin = st[0];
    const uint raw_eq_cnt = st[2];

    // Pass 2 (DRAM pass #2, FINAL DRAM pass when `raw_eq_cnt <= 1024`):
    // Collect strictly-above items into `gt_idx` and threshold-bin items into aliased `shared_8k`.
    for (uint e = tid; e < active; e += TG) {
        const uint k = qwen4_ordered_key_32(row_s[e]);
        const uint b = k >> 21u;
        if (b > hi_bin) {
            const uint pos = atomic_fetch_add_explicit(&hist_sub[0], 1u, memory_order_relaxed);
            if (pos < k_sel && pos < 512u) gt_idx[pos] = e;
        } else if (b == hi_bin && raw_eq_cnt <= 1024u) {
            const uint pos = atomic_fetch_add_explicit(&hist_sub[1], 1u, memory_order_relaxed);
            if (pos < 1024u) {
                atomic_store_explicit(&shared_8k[pos], e, memory_order_relaxed);
                atomic_store_explicit(&shared_8k[1024u + pos], k, memory_order_relaxed);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint real_gt = metal::min(atomic_load_explicit(&hist_sub[0], memory_order_relaxed), k_sel);
    const uint need = k_sel - real_gt;

    if (need > 0u && raw_eq_cnt <= 1024u) {
        // Pure in-SRAM refinement over `eq_idx`/`eq_key` (`shared_8k[0..2047]`) using `hist_sub[0..127]`.
        const uint real_eq = metal::min(atomic_load_explicit(&hist_sub[1], memory_order_relaxed), 1024u);
        if (tid == 0u) {
            st[0] = hi_bin << 21u;
            st[1] = need;
            st[2] = real_eq;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int pass = 0; pass < 2; ++pass) {
            const uint sh = (pass == 0) ? 14u : 8u;
            const uint nbins = (pass == 0) ? 128u : 64u;
            const uint bmask = nbins - 1u;
            const uint pmask = (pass == 0) ? 0xFFE00000u : 0xFFFFC000u;
            const uint pref = st[0];
            const uint rem = st[1];
            if (tid < nbins) atomic_store_explicit(&hist_sub[tid], 0u, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint i = tid; i < real_eq; i += TG) {
                const uint kv = atomic_load_explicit(&shared_8k[1024u + i], memory_order_relaxed);
                if ((kv & pmask) == pref) {
                    atomic_fetch_add_explicit(&hist_sub[(kv >> sh) & bmask], 1u, memory_order_relaxed);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint c = (tid < nbins)
                ? atomic_load_explicit(&hist_sub[nbins - 1u - tid], memory_order_relaxed)
                : 0u;
            const uint sg_pref = metal::simd_prefix_inclusive_sum(c);
            if (lane == 31u) sg_tot[sg] = sg_pref;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0u) {
                const uint v = (lane < 16u) ? sg_tot[lane] : 0u;
                const uint ex = metal::simd_prefix_exclusive_sum(v);
                if (lane < 16u) sg_base[lane] = ex;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint before = sg_base[sg] + (sg_pref - c);
            if (tid < nbins && before < rem && before + c >= rem) {
                st[0] = pref | ((nbins - 1u - tid) << sh);
                st[1] = rem - before;
                st[2] = c;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        const uint thresh24 = st[0];
        const uint tie_keep = st[1];
        if (tid == 0u) atomic_store_explicit(&hist_sub[0], real_gt, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint i = tid; i < real_eq; i += TG) {
            const uint kv = atomic_load_explicit(&shared_8k[1024u + i], memory_order_relaxed);
            const uint kv24 = kv & 0xFFFFFF00u;
            bool pick = (kv24 > thresh24);
            if (kv24 == thresh24) {
                const uint my_e = atomic_load_explicit(&shared_8k[i], memory_order_relaxed);
                uint larger = 0u;
                for (uint j = 0u; j < real_eq; ++j) {
                    const uint kj = atomic_load_explicit(&shared_8k[1024u + j], memory_order_relaxed);
                    if ((kj & 0xFFFFFF00u) == thresh24) {
                        const uint ej = atomic_load_explicit(&shared_8k[j], memory_order_relaxed);
                        if (kj > kv || (kj == kv && ej > my_e)) ++larger;
                    }
                }
                pick = (larger < tie_keep);
            }
            if (pick) {
                const uint pos = atomic_fetch_add_explicit(&hist_sub[0], 1u, memory_order_relaxed);
                if (pos < k_sel && pos < 512u) {
                    gt_idx[pos] = atomic_load_explicit(&shared_8k[i], memory_order_relaxed);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    } else if (need > 0u) {
        // Overflow-safe exact global 3-pass radix refinement when >1024 blocks fall into `hi_bin`
        // (e.g. >1024 tied `0.0` ReLU scores). Reuses dead `shared_8k[0..255]` with ZERO host sync!
        if (tid == 0u) {
            st[0] = hi_bin << 21u;
            st[1] = need;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint shifts[3] = {14u, 8u, 0u};
        const uint nbins_arr[3] = {128u, 64u, 256u};
        const uint pmasks[3] = {0xFFE00000u, 0xFFFFC000u, 0xFFFFFF00u};
        for (int pass = 0; pass < 3; ++pass) {
            const uint sh = shifts[pass];
            const uint nbins = nbins_arr[pass];
            const uint bmask = nbins - 1u;
            const uint pmask = pmasks[pass];
            const uint pref = st[0];
            const uint rem = st[1];
            if (tid < nbins) atomic_store_explicit(&shared_8k[tid], 0u, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint e = tid; e < active; e += TG) {
                const uint k = qwen4_ordered_key_32(row_s[e]);
                if ((k & pmask) == pref) {
                    atomic_fetch_add_explicit(&shared_8k[(k >> sh) & bmask], 1u, memory_order_relaxed);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint c = (tid < nbins)
                ? atomic_load_explicit(&shared_8k[nbins - 1u - tid], memory_order_relaxed)
                : 0u;
            const uint sg_pref = metal::simd_prefix_inclusive_sum(c);
            if (lane == 31u) sg_tot[sg] = sg_pref;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0u) {
                const uint v = (lane < 16u) ? sg_tot[lane] : 0u;
                const uint ex = metal::simd_prefix_exclusive_sum(v);
                if (lane < 16u) sg_base[lane] = ex;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint before = sg_base[sg] + (sg_pref - c);
            if (tid < nbins && before < rem && before + c >= rem) {
                st[0] = pref | ((nbins - 1u - tid) << sh);
                st[1] = rem - before;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        const uint thresh32 = st[0];
        if (tid == 0u) atomic_store_explicit(&hist_sub[0], real_gt, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint e = tid; e < active; e += TG) {
            const uint k = qwen4_ordered_key_32(row_s[e]);
            if ((k >> 21u) == hi_bin && k > thresh32) {
                const uint pos = atomic_fetch_add_explicit(&hist_sub[0], 1u, memory_order_relaxed);
                if (pos < k_sel && pos < 512u) gt_idx[pos] = e;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint cur_cnt = metal::min(atomic_load_explicit(&hist_sub[0], memory_order_relaxed), k_sel);
        if (cur_cnt < k_sel) {
            uint chunk_end = active;
            while (cur_cnt < k_sel && chunk_end > 0u) {
                const uint rem = k_sel - cur_cnt;
                const uint chunk_lo = (chunk_end > TG) ? (chunk_end - TG) : 0u;
                uint my_e = 0u;
                uint hit = 0u;
                if (tid < (chunk_end - chunk_lo)) {
                    my_e = chunk_end - 1u - tid;
                    const uint k = qwen4_ordered_key_32(row_s[my_e]);
                    if (k == thresh32) hit = 1u;
                }
                const uint sg_pref = metal::simd_prefix_inclusive_sum(hit);
                if (lane == 31u) sg_tot[sg] = sg_pref;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (sg == 0u) {
                    const uint v = (lane < 16u) ? sg_tot[lane] : 0u;
                    const uint ex = metal::simd_prefix_exclusive_sum(v);
                    if (lane < 16u) sg_base[lane] = ex;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                const uint rank = sg_base[sg] + (sg_pref - hit);
                if (hit != 0u && rank < rem && cur_cnt + rank < 512u) {
                    gt_idx[cur_cnt + rank] = my_e;
                }
                const uint chunk_hits = sg_base[15] + sg_tot[15];
                cur_cnt += metal::min(chunk_hits, rem);
                chunk_end = chunk_lo;
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            if (tid == 0u) atomic_store_explicit(&hist_sub[0], cur_cnt, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    // 14-barrier hybrid register-shuffle (`simd_shuffle_xor`) + SRAM 512-element bitonic sort.
    const uint picked = metal::min(atomic_load_explicit(&hist_sub[0], memory_order_relaxed), k_sel);
    uint val = (tid < picked) ? gt_idx[tid] : 0xFFFFFFFFu;
    for (uint size = 2u; size <= 32u; size <<= 1u) {
        const bool dir = ((tid & size) == 0u);
        for (uint stride = size >> 1u; stride > 0u; stride >>= 1u) {
            const uint other = metal::simd_shuffle_xor(val, ushort(stride));
            const bool want_min = (dir == ((lane & stride) == 0u));
            val = want_min ? metal::min(val, other) : metal::max(val, other);
        }
    }
    gt_idx[tid] = val;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint size = 64u; size <= 512u; size <<= 1u) {
        const bool dir = ((tid & size) == 0u);
        for (uint stride = size >> 1u; stride >= 32u; stride >>= 1u) {
            const uint partner = tid ^ stride;
            if (partner > tid) {
                const uint a = gt_idx[tid];
                const uint b = gt_idx[partner];
                if ((a > b) == dir) {
                    gt_idx[tid] = b;
                    gt_idx[partner] = a;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        val = gt_idx[tid];
        for (uint stride = 16u; stride > 0u; stride >>= 1u) {
            const uint other = metal::simd_shuffle_xor(val, ushort(stride));
            const bool want_min = (dir == ((lane & stride) == 0u));
            val = want_min ? metal::min(val, other) : metal::max(val, other);
        }
        if (size < 512u) {
            gt_idx[tid] = val;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (tid < k_sel) {
        out_row[tid] = (tid < picked) ? int(val) : -1;
    }
"""


@functools.lru_cache(maxsize=None)
def _get_indexer_score_scalar_m12_kernel():
    return mx.fast.metal_kernel(
        name="coastline_qwen4_qsa_indexer_score_scalar_m12",
        input_names=["queries", "pooled", "params"],
        output_names=["scores"],
        source=_INDEXER_SCORE_SCALAR_M12_SRC,
        header=_QSA_IO_HEADER,
        ensure_row_contiguous=True,
    )


@functools.lru_cache(maxsize=None)
def _get_bitonic_topk_kernel():
    return mx.fast.metal_kernel(
        name="coastline_qwen4_qsa_topk_bitonic_2pass",
        input_names=["scores", "params"],
        output_names=["indices"],
        source=_BITONIC_TOPK_SRC,
        header=_QSA_IO_HEADER,
        ensure_row_contiguous=True,
    )


@functools.lru_cache(maxsize=None)
def _get_indexer_score_narrow_kernel():
    return mx.fast.metal_kernel(
        name="coastline_qwen4_qsa_indexer_score_narrow_low_tg",
        input_names=["queries", "pooled", "params"],
        output_names=["scores"],
        source=_INDEXER_SCORE_NARROW_SRC,
        header=_QSA_MMA_HEADER,
        ensure_row_contiguous=True,
    )


@functools.lru_cache(maxsize=None)
def _get_indexer_score_staged_kernel():
    return mx.fast.metal_kernel(
        name="coastline_qwen4_qsa_indexer_score_staged",
        input_names=["queries", "pooled", "params"],
        output_names=["scores"],
        source=_INDEXER_SCORE_STAGED_SRC,
        header=_QSA_MMA_HEADER,
        ensure_row_contiguous=True,
    )


@functools.lru_cache(maxsize=None)
def _get_ascending_topk_kernel():
    return mx.fast.metal_kernel(
        name="coastline_qwen4_qsa_topk_ascending",
        input_names=["scores", "params"],
        output_names=["indices"],
        source=_ASCENDING_TOPK_SRC,
        header=_QSA_IO_HEADER,
        ensure_row_contiguous=True,
    )


def qwen4_qsa_indexer_select(
    idx_q: mx.array,
    pooled_k: mx.array,
    offset: Union[int, mx.array],
    top_k: int = 512,
    compress_ratio: int = 4,
) -> mx.array:
    """2-launch exact QSA block selector returning ascending `int32` `[B, M, min(top_k, N)]`.

    Replaces unfused `matmul` + ReLU-sum + causal mask + `argpartition` + `sort`:
      - Launch 1 (MMA Score + ReLU-sum + strict causal mask `blk >= (offset + row + 1) // compress_ratio`):
        - `M <= 8`: 2-SG 8-row strip (`DK=32`, 7.5 KB TG SRAM for BF16/FP16).
        - `M > 8`: 4-SG `32x64` staged tile (`DK=64`, 13.5 KB TG SRAM for BF16/FP16).
      - Launch 2: 256-thread 4-pass 8-bit radix top-k (`1.1 KB` TG SRAM), emitting
        already-ascending valid block indices `< complete_blks` followed by `-1` sentinels.

    Args:
      idx_q:    `[B, M, 4, 128]` normalized & RoPE'd indexer queries (BF16/FP16/FP32).
      pooled_k: `[B, N, 128]` pooled & RoPE'd indexer keys (same dtype as `idx_q`, or cast).
      offset:   Starting token offset of row 0 (`int` or scalar `mx.array`).
      top_k:    Number of top blocks to select (default `512`).
      compress_ratio: Tokens per compressed block (default `4`).
    """
    if idx_q.ndim != 4 or pooled_k.ndim != 3:
        raise ValueError(
            f"qwen4_qsa_indexer_select expects idx_q [B,M,4,128] & pooled_k [B,N,128], "
            f"got {idx_q.shape} & {pooled_k.shape}"
        )
    b, m, h, d = (int(s) for s in idx_q.shape)
    bk, n_blocks, dk = (int(s) for s in pooled_k.shape)
    if bk != b or dk != d:
        raise ValueError(f"Mismatched idx_q={idx_q.shape} and pooled_k={pooled_k.shape}")

    comp = int(compress_ratio)
    k_req = int(top_k)
    if comp < 1 or k_req < 0:
        raise ValueError(f"Invalid compress_ratio={comp}, top_k={k_req}")

    k_sel = min(k_req, n_blocks)
    if b == 0 or m == 0 or k_sel == 0:
        return mx.zeros((b, m, k_sel), dtype=mx.int32)

    off_i = _offset_to_int(offset)

    # Exact fast-path when all blocks fit inside budget (`N <= top_k`): no scoring needed.
    if n_blocks <= k_req:
        q_pos = mx.arange(off_i, off_i + m, dtype=mx.int32)[:, None]
        complete_blks = (q_pos + 1) // comp
        blk_ids = mx.arange(n_blocks, dtype=mx.int32)[None, :]
        row_sel = mx.where(blk_ids < complete_blks, blk_ids, mx.array(-1, dtype=mx.int32))
        return mx.broadcast_to(row_sel[None, :, :], (b, m, n_blocks))

    if (
        not qwen4_qsa_fast_indexer_enabled()
        or h != 4
        or d != 128
        or idx_q.dtype not in (mx.bfloat16, mx.float16, mx.float32)
    ):
        scores = mx.matmul(
            idx_q.astype(mx.float32),
            pooled_k.astype(mx.float32)[:, None, :, :].swapaxes(-1, -2),
        )
        scores = mx.sum(mx.maximum(scores, 0.0), axis=2) / math.sqrt(float(d))
        q_pos = mx.arange(off_i, off_i + m, dtype=mx.int32)[:, None]
        complete_blks = (q_pos + 1) // comp
        blk_ids = mx.arange(n_blocks, dtype=mx.int32)[None, :]
        scores = mx.where(blk_ids < complete_blks, scores, mx.array(-3.4e38, dtype=mx.float32))
        top_blk = mx.argpartition(-scores, kth=k_sel - 1, axis=-1)[..., :k_sel].astype(mx.int32)
        top_blk = mx.sort(top_blk, axis=-1)
        return mx.where(top_blk < complete_blks[None, :, :], top_blk, mx.array(-1, dtype=mx.int32))

    dt = idx_q.dtype
    pk = pooled_k if pooled_k.dtype == dt else pooled_k.astype(dt)
    score_params = _get_i32_params(off_i, comp)

    if m <= 2 and qwen4_qsa_score_m12_enabled():
        tiles_16 = (n_blocks + 15) // 16
        score_kernel = _get_indexer_score_scalar_m12_kernel()
        scores = score_kernel(
            inputs=[idx_q, pk, score_params],
            template=[("T", dt), ("MAX_M", m)],
            output_shapes=[(b, m, n_blocks)],
            output_dtypes=[mx.float32],
            grid=(tiles_16 * 128, b, 1),
            threadgroup=(128, 1, 1),
        )[0]
    elif m <= 8:
        tiles_n = (n_blocks + 63) // 64
        score_kernel = _get_indexer_score_narrow_kernel()
        scores = score_kernel(
            inputs=[idx_q, pk, score_params],
            template=[("T", dt), ("DK", 32)],
            output_shapes=[(b, m, n_blocks)],
            output_dtypes=[mx.float32],
            grid=(tiles_n * 64, b, 1),
            threadgroup=(64, 1, 1),
        )[0]
    else:
        tiles_n = (n_blocks + 63) // 64
        dk_staged = 64 if dt in (mx.bfloat16, mx.float16) else 32
        tiles_m = (m + 31) // 32
        score_kernel = _get_indexer_score_staged_kernel()
        scores = score_kernel(
            inputs=[idx_q, pk, score_params],
            template=[("T", dt), ("DK", dk_staged)],
            output_shapes=[(b, m, n_blocks)],
            output_dtypes=[mx.float32],
            grid=(tiles_n * 128, tiles_m, b),
            threadgroup=(128, 1, 1),
        )[0]

    if k_sel <= 512 and qwen4_qsa_topk_bitonic_enabled():
        topk_kernel = _get_bitonic_topk_kernel()
        return topk_kernel(
            inputs=[scores, _get_i32_params(k_sel, off_i, comp, m)],
            output_shapes=[(b, m, k_sel)],
            output_dtypes=[mx.int32],
            grid=(512, b * m, 1),
            threadgroup=(512, 1, 1),
        )[0]

    topk_kernel = _get_ascending_topk_kernel()
    return topk_kernel(
        inputs=[scores, _get_i32_params(k_sel, off_i, comp, m)],
        output_shapes=[(b, m, k_sel)],
        output_dtypes=[mx.int32],
        grid=(256, b * m, 1),
        threadgroup=(256, 1, 1),
    )[0]


# ==============================================================================
# 4. Wave 4.2: Exact Per-Query GQA-8 Sparse Prefill Split (Contiguous KV, 11.4 KB TG)
# ==============================================================================


def _normalize_top_blocks(top_blocks: mx.array, q_len: int) -> Tuple[mx.array, int]:
    tb = top_blocks
    if tb.ndim == 4 and int(tb.shape[0]) == 1 and int(tb.shape[1]) == 1:
        tb = tb[0, 0]
    elif tb.ndim == 3 and int(tb.shape[0]) == 1:
        tb = tb[0]
    if tb.ndim != 2 or int(tb.shape[0]) != q_len:
        raise ValueError(
            f"top_blocks must have shape ({q_len}, k_sel), (1, {q_len}, k_sel), or "
            f"(1, 1, {q_len}, k_sel); got {top_blocks.shape}"
        )
    k_sel = int(tb.shape[1])
    if k_sel == 0:
        return _get_dummy_i32(), 0
    return mx.contiguous(tb.astype(mx.int32)), k_sel


def _normalize_tree_mask(tree_mask: Union[mx.array, Sequence[int]], l_q: int) -> mx.array:
    """Validate and normalize `[L_q]` (or `[1, L_q]`) tree ancestor bitmask to contiguous `uint32`."""
    if not isinstance(tree_mask, mx.array):
        seq = [int(x) for x in tree_mask]
        if len(seq) != l_q:
            raise ValueError(f"tree_mask length must be {l_q}, got {len(seq)}")
        return mx.array(seq, dtype=mx.uint32)
    tm = tree_mask
    if tm.ndim == 2 and int(tm.shape[0]) == 1:
        tm = tm[0]
    if tm.ndim != 1 or int(tm.shape[0]) != l_q:
        raise ValueError(f"tree_mask must have shape ({l_q},) or (1, {l_q}), got {tree_mask.shape}")
    return mx.contiguous(tm if tm.dtype == mx.uint32 else tm.astype(mx.uint32))


def _build_tree_visibility_mask(
    tree_mask_u32: mx.array,
    past_len: int,
    q_len: int,
    k_len: int,
) -> mx.array:
    """Build exact `(q_len, k_len)` boolean visibility mask for tree-masked causal attention."""
    q_abs = mx.arange(past_len, past_len + q_len, dtype=mx.int32)[:, None]
    k_pos = mx.arange(k_len, dtype=mx.int32)[None, :]
    in_past = k_pos < past_len
    rel = mx.maximum(mx.zeros_like(k_pos), k_pos - past_len)
    in_tree_range = (k_pos >= past_len) & (k_pos <= q_abs) & (rel < 32)
    rel_u32 = mx.minimum(rel, mx.array(31, dtype=mx.int32)).astype(mx.uint32)
    bit_set = ((tree_mask_u32[:, None] >> rel_u32) & mx.array(1, dtype=mx.uint32)) != 0
    return in_past | (in_tree_range & bit_set)


def _reference_sparse_qsa_sdpa(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    top_blocks: mx.array,
    past_len: int,
    scale: float,
    compress_ratio: int,
    tree_mask_u32: Optional[mx.array] = None,
) -> mx.array:
    """Exact per-query masked SDPA fallback matching QSA complete blocks + causal tail (+ optional tree)."""
    q_len = int(q.shape[2])
    k_len = int(k.shape[2])
    tb_2d, k_sel = _normalize_top_blocks(top_blocks, q_len)

    q_abs = mx.arange(past_len, past_len + q_len, dtype=mx.int32)[:, None]  # (qL, 1)
    if tree_mask_u32 is not None:
        complete_blks = mx.full((q_len, 1), past_len // compress_ratio, dtype=mx.int32)
    else:
        complete_blks = (q_abs + 1) // compress_ratio  # (qL, 1)
    n_blocks_tot = k_len // compress_ratio
    k_pos = mx.arange(k_len, dtype=mx.int32)[None, :]  # (1, kL)

    if k_sel > 0 and n_blocks_tot > 0:
        valid = (tb_2d >= 0) & (tb_2d < complete_blks) & (tb_2d < n_blocks_tot)
        safe_idx = mx.where(valid, tb_2d, mx.zeros_like(tb_2d))
        blk_mask = mx.zeros((q_len, n_blocks_tot), dtype=mx.int32)
        q_idx_arr = mx.arange(q_len, dtype=mx.int32)[:, None]
        blk_mask = blk_mask.at[q_idx_arr, safe_idx].add(valid.astype(mx.int32))
        tok_mask = mx.repeat(blk_mask > 0, compress_ratio, axis=-1)
        if n_blocks_tot * compress_ratio < k_len:
            pad_tail = mx.zeros((q_len, k_len - n_blocks_tot * compress_ratio), dtype=mx.bool_)
            tok_mask = mx.concatenate([tok_mask, pad_tail], axis=-1)
    else:
        tok_mask = mx.zeros((q_len, k_len), dtype=mx.bool_)

    tail_mask = (k_pos >= complete_blks * compress_ratio) & (k_pos <= q_abs)
    causal_mask = (tok_mask | tail_mask) & (k_pos <= q_abs)
    if tree_mask_u32 is not None:
        causal_mask = causal_mask & _build_tree_visibility_mask(tree_mask_u32, past_len, q_len, k_len)
    return mx.fast.scaled_dot_product_attention(
        q, k, v, scale=scale, mask=causal_mask[None, None, :, :]
    )


def _make_sparse_split_source(is_16bit: bool) -> str:
    """Build MSL source for GQA-8 sparse prefill split (KMODE=0 pipelined on 16-bit, KMODE=1 on FP32)."""
    if is_16bit:
        ks_decl = "threadgroup uint4 Ks_u4[2 * (BK / 2) * (LDKS / 8)];\n    threadgroup T* Ks = reinterpret_cast<threadgroup T*>(Ks_u4);"
        score_body = r"""
            threadgroup T* Kmine = Ks + g * (BK / 2) * LDKS;
            uint4 kreg[8];
            int kpos[8];
            QSA_PRAGMA_UNROLL
            for (short i = 0; i < 8; ++i) {
                kpos[i] = selected_pos[32 * g + (int(simd_lane_id) + 32 * i) / (KC / 8)];
            }
            QSA_PRAGMA_UNROLL
            for (short i = 0; i < 8; ++i) {
                const int d8 = (int(simd_lane_id) + 32 * i) % (KC / 8);
                kreg[i] = (kpos[i] >= 0)
                    ? qsa_load_u4_16bit<T>(k_base + size_t(kpos[i]) * size_t(D) + size_t(d8 * 8))
                    : uint4(0u);
            }
            for (short dchunk = 0; dchunk < D / KC; ++dchunk) {
                QSA_PRAGMA_UNROLL
                for (short i = 0; i < 8; ++i) {
                    const int elem = int(simd_lane_id) + 32 * i;
                    *(reinterpret_cast<threadgroup uint4*>(Kmine + (elem / (KC / 8)) * LDKS)
                        + (elem % (KC / 8))) = kreg[i];
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
                if (dchunk + 1 < D / KC) {
                    QSA_PRAGMA_UNROLL
                    for (short i = 0; i < 8; ++i) {
                        const int d8 = (int(simd_lane_id) + 32 * i) % (KC / 8);
                        kreg[i] = (kpos[i] >= 0)
                            ? qsa_load_u4_16bit<T>(
                                k_base + size_t(kpos[i]) * size_t(D)
                                    + size_t((dchunk + 1) * KC + d8 * 8))
                            : uint4(0u);
                    }
                }
                QSA_PRAGMA_UNROLL
                for (short dd = 0; dd < KC / kFragSize; ++dd) {
                    const short d = dchunk * KC + dd * kFragSize;
                    const float2 q2 = qsa_load2_f32<T>(q_row + size_t(d));
                    Qtile.frag_at(0, 0)[0] = q2.x;
                    Qtile.frag_at(0, 0)[1] = q2.y;
                    Khalf.template load<T, 1, 1, 1, LDKS>(
                        &Kmine[sn * LDKS + sm + dd * kFragSize]);
                    qsa_tile_matmad<float, 1, TKH, 1>(Shalf, Qtile, Khalf, Shalf);
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        """
    else:
        ks_decl = ""
        score_body = r"""
            int kp[TKH][2];
            QSA_PRAGMA_UNROLL
            for (short j = 0; j < TKH; ++j) {
                QSA_PRAGMA_UNROLL
                for (short e = 0; e < 2; ++e) {
                    kp[j][e] = selected_pos[32 * g + 8 * j + sn + e];
                }
            }
            for (short dd = 0; dd < DSTEPS; ++dd) {
                const float2 q2 = qsa_load2_f32<T>(q_row + size_t(dd * 8));
                Qtile.frag_at(0, 0)[0] = q2.x;
                Qtile.frag_at(0, 0)[1] = q2.y;
                QSA_PRAGMA_UNROLL
                for (short j = 0; j < TKH; ++j) {
                    QSA_PRAGMA_UNROLL
                    for (short e = 0; e < 2; ++e) {
                        const int p = kp[j][e];
                        Khalf.frag_at(0, j)[e] = (p >= 0)
                            ? float(k_base[size_t(p) * size_t(D) + size_t(dd * 8 + sm)])
                            : 0.0f;
                    }
                }
                qsa_tile_matmad<float, 1, TKH, 1>(Shalf, Qtile, Khalf, Shalf);
            }
        """

    return f"""
    constexpr int GQA = 8;
    constexpr int D = 256;
    constexpr int BK = 64;
    constexpr short kFragSize = 8;
    constexpr int TK = BK / kFragSize;      // 8 key frags per tile
    constexpr int TKH = TK / 2;             // 4 key frags per SG
    constexpr int DSTEPS = D / kFragSize;   // 32 dim steps
    constexpr int OFR = D / 2 / kFragSize;  // 16 output frags per SG
    constexpr short LDS = BK + 4;           // 68 floats (2,176 B)
    constexpr short KC = 64;
    constexpr short LDKS = KC + 8;          // 72 x 2B = 144 B (16B aligned)

    const uint simd_lane_id = thread_index_in_simdgroup;
    const uint simd_group_id = simdgroup_index_in_threadgroup;
    const uint3 tid = threadgroup_position_in_grid;
    const uint qL = uint(queries_shape[2]);
    const uint kv_heads = uint(keys_shape[1]);
    const uint kL = uint(keys_shape[2]);
    if (tid.x >= qL || tid.y >= kv_heads) return;

    const int lane = int(simd_group_id * 32u + simd_lane_id);
    const int g = int(simd_group_id);
    const int q_pos = int(tid.x);
    const int kv_head = int(tid.y);

    const int past_len = params[0];
    const int k_sel = params[1];
    const int comp = params[2];
    const float scale_log2 = scale_arr[0];

    threadgroup float Ss[GQA * LDS];
    threadgroup int selected_pos[BK];
    threadgroup int sg_valid[2];
    {ks_decl}

    using Frag = QsaBaseMMAFrag<float>;
    QsaMMATile<float, 1, 1> Qtile;
    QsaMMATile<float, 1, TKH> Khalf;
    QsaMMATile<float, 1, TKH> Shalf;
    QsaMMATile<float, 1, TK> Stile;
    QsaMMATile<float, 1, 1> Vtile;
    QsaMMATile<float, 1, OFR> Otile;
    Otile.clear();

    const short2 simd_coord = Frag::get_coord(ushort(simd_lane_id));
    const short sm = simd_coord.y;
    const short sn = simd_coord.x;

    float max_score[1] = {{ qsa_neg_flt_max() }};
    float sum_score[1] = {{ 0.0f }};

    const int query_head_base = kv_head * GQA;
    const device T* q_row = queries
        + (size_t(query_head_base + sm) * size_t(qL) + size_t(q_pos)) * size_t(D)
        + size_t(sn);
    const device T* k_base = keys + size_t(kv_head) * size_t(kL) * size_t(D);
    const device T* v_base = values + size_t(kv_head) * size_t(kL) * size_t(D);
    const size_t topk_row = size_t(q_pos) * size_t(k_sel);

    const int q_abs = past_len + q_pos;
    const int complete_blocks = (q_abs + 1) / comp;
    const int k_sel_toks = k_sel * comp;
    const int selected_tokens = k_sel_toks + (comp - 1);
    const int n_tiles = (selected_tokens + BK - 1) / BK;

    for (int ktile = 0; ktile < n_tiles; ++ktile) {{
        const int topk_off = ktile * BK;
        const int slot = topk_off + lane;
        int k_pos = -1;
        if (slot < k_sel_toks) {{
            const int block_slot = slot / comp;
            const int raw_block = selected[topk_row + size_t(block_slot)];
            if (raw_block >= 0 && raw_block < complete_blocks) {{
                const long candidate = long(raw_block) * long(comp) + long(slot % comp);
                if (candidate < long(kL) && candidate <= long(q_abs)) {{
                    k_pos = int(candidate);
                }}
            }}
        }} else if (slot < selected_tokens) {{
            const int candidate = complete_blocks * comp + (slot - k_sel_toks);
            if (candidate < int(kL) && candidate <= q_abs) {{
                k_pos = candidate;
            }}
        }}
        selected_pos[lane] = k_pos;
        const int v_any = metal::simd_any(k_pos >= 0) ? 1 : 0;
        if (simd_lane_id == 0u) sg_valid[g] = v_any;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if ((sg_valid[0] | sg_valid[1]) == 0) {{
            threadgroup_barrier(mem_flags::mem_threadgroup);
            continue;
        }}

        Shalf.clear();
        {{
            {score_body}
        }}
        QSA_PRAGMA_UNROLL
        for (short j = 0; j < TKH; ++j) {{
            Ss[sm * LDS + 32 * g + 8 * j + sn] = Shalf.frag_at(0, j)[0];
            Ss[sm * LDS + 32 * g + 8 * j + sn + 1] = Shalf.frag_at(0, j)[1];
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        QSA_PRAGMA_UNROLL
        for (short j = 0; j < TK; ++j) {{
            Stile.frag_at(0, j)[0] = Ss[sm * LDS + 8 * j + sn];
            Stile.frag_at(0, j)[1] = Ss[sm * LDS + 8 * j + sn + 1];
        }}

        QSA_PRAGMA_UNROLL
        for (short i = 0; i < decltype(Stile)::kElemsPerTile; ++i) {{
            Stile.elems()[i] *= scale_log2;
        }}
        QSA_PRAGMA_UNROLL
        for (short j = 0; j < decltype(Stile)::kTileCols; ++j) {{
            const short col_pos = sn + j * 8;
            QSA_PRAGMA_UNROLL
            for (short e = 0; e < 2; ++e) {{
                if (selected_pos[col_pos + e] < 0) {{
                    Stile.frag_at(0, j)[e] = -INFINITY;
                }}
            }}
        }}

        float new_max[1] = {{ max_score[0] }};
        Stile.template row_reduce<QsaMaxOp>(new_max);
        Stile.template row_bin_op<QsaExpSubOp>(new_max);
        float factor[1] = {{ metal::fast::exp2(max_score[0] - new_max[0]) }};
        max_score[0] = new_max[0];
        float sum_score_tmp[1] = {{ 0.0f }};
        Stile.template row_reduce<QsaSumOp>(sum_score_tmp);
        sum_score[0] = sum_score[0] * factor[0] + sum_score_tmp[0];
        Otile.template row_bin_op<QsaMulOp>(factor);

        int vp[TK];
        QSA_PRAGMA_UNROLL
        for (short ik = 0; ik < TK; ++ik) {{
            vp[ik] = selected_pos[ik * 8 + sm];
        }}
        for (short id = 0; id < OFR; ++id) {{
            const int dcol = 128 * g + id * 8 + sn;
            QSA_PRAGMA_UNROLL
            for (short ik = 0; ik < TK; ++ik) {{
                const int p = vp[ik];
                if (p >= 0) {{
                    const float2 v2 = qsa_load2_f32<T>(v_base + size_t(p) * size_t(D) + size_t(dcol));
                    Vtile.frag_at(0, 0)[0] = v2.x;
                    Vtile.frag_at(0, 0)[1] = v2.y;
                }} else {{
                    Vtile.frag_at(0, 0) = float2(0.0f);
                }}
                Frag::mma(
                    Otile.frag_at(0, id),
                    Stile.frag_at(0, ik),
                    Vtile.frag_at(0, 0),
                    Otile.frag_at(0, id));
            }}
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }}

    if (sum_score[0] == 0.0f) sum_score[0] = 1.0f;
    Otile.template row_bin_op<QsaDivOp>(sum_score);
    const int o_ld = int(qL) * D;
    device T* out = output
        + size_t(query_head_base + sm) * size_t(o_ld)
        + size_t(q_pos) * size_t(D)
        + size_t(128 * g + sn);
    Otile.template store_safe<T, 1, 1>(out, o_ld, short2(128 - sn, GQA - sm));
"""


@functools.lru_cache(maxsize=None)
def _get_qsa_sparse_split_kernel(is_16bit: bool):
    tag = "16b" if is_16bit else "f32"
    return mx.fast.metal_kernel(
        name=f"coastline_qwen4_qsa_sparse_split_gqa8_{tag}",
        input_names=["queries", "keys", "values", "selected", "params", "scale_arr"],
        output_names=["output"],
        source=_make_sparse_split_source(is_16bit),
        header=_QSA_MMA_HEADER,
        ensure_row_contiguous=True,
    )


def qwen4_qsa_sparse_prefill_split(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    top_blocks: mx.array,
    past_len: int,
    scale: float,
    compress_ratio: int = 4,
) -> mx.array:
    """Exact per-query GQA=8 (`16Q/2KV, D=256`) sparse prefill reading contiguous KV directly.

    Zero KV gather copy, zero dense boolean mask, zero wasted padding rows:
      - `grid = (qL * 32, kv_heads * 2, 1)`, `threadgroup = (32, 2, 1)` (64 threads).
      - SG 0/1 split 64 keys 32+32 for QK (`KC=64` pipelined key-major `Ks`, `11.4 KB` TG SRAM
        on BF16/FP16), exchange `8x64` scores in `Ss[8*68]`, run exact `exp2` online softmax,
        and split `D=256` 128+128 for PV.
      - Strictly causal over selected complete blocks `[0 .. complete_blks)` plus exact
        incomplete causal tail `[complete_blks * compress_ratio .. past_len + q_idx + 1)`.
    """
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4 or int(q.shape[0]) != 1:
        raise ValueError(
            f"qwen4_qsa_sparse_prefill_split expects B=1 4D tensors, got q={q.shape}, k={k.shape}, v={v.shape}"
        )
    h_q = int(q.shape[1])
    q_len = int(q.shape[2])
    d = int(q.shape[3])
    h_kv = int(k.shape[1])
    k_len = int(k.shape[2])
    if d != 256 or h_q != h_kv * 8 or tuple(int(s) for s in v.shape) != tuple(int(s) for s in k.shape):
        raise ValueError(
            f"qwen4_qsa_sparse_prefill_split requires GQA=8 & D=256, got q={q.shape}, k={k.shape}, v={v.shape}"
        )
    if int(k.shape[0]) != 1 or int(k.shape[3]) != 256:
        raise ValueError(f"Expected k/v shape (1, {h_kv}, kL, 256), got {k.shape}")

    comp = int(compress_ratio)
    past = int(past_len)
    if comp < 1 or past < 0 or past + q_len > k_len:
        raise ValueError(f"Invalid past_len={past}, qL={q_len}, kL={k_len}, compress_ratio={comp}")
    if q_len == 0:
        return mx.zeros((1, h_q, 0, d), dtype=q.dtype)

    tb_2d, k_sel = _normalize_top_blocks(top_blocks, q_len)
    if (
        not qwen4_qsa_sparse_split_enabled()
        or q.dtype not in (mx.bfloat16, mx.float16, mx.float32)
        or k.dtype != q.dtype
        or v.dtype != q.dtype
    ):
        return _reference_sparse_qsa_sdpa(q, k, v, tb_2d, past, scale, comp)

    is_16bit = q.dtype in (mx.bfloat16, mx.float16)
    kernel = _get_qsa_sparse_split_kernel(is_16bit)
    scale_log2 = float(scale) * (1.0 / math.log(2.0))
    return kernel(
        inputs=[
            q,
            k,
            v,
            tb_2d,
            _get_i32_params(past, k_sel, comp),
            _get_f32_buf(scale_log2),
        ],
        template=[("T", q.dtype)],
        output_shapes=[(1, h_q, q_len, d)],
        output_dtypes=[q.dtype],
        grid=(q_len * 32, h_kv * 2, 1),
        threadgroup=(32, 2, 1),
    )[0]


# ==============================================================================
# 5. Wave 4.3: Parallel QK + Ordered Multi-Partition PV Sparse Decode (WM=1, GQA=8)
# ==============================================================================


def _make_parallel_qk_source(is_16bit: bool) -> str:
    """Launch 1: WM=1 (32 threads/TG, zero idle SG waste on GQA=8) contiguous-KV parallel QK."""
    if is_16bit:
        # Double-buffered DC=32 software-pipelined QK:
        # Qs[2][8 * 40] = 1,280 B + Ks[2][64 * 40] = 10,240 B + selected_pos[64] = 256 B => 11.5 KB!
        body = r"""
    constexpr int DC = 32;
    constexpr int LDQ = DC + 8;   // 40 x 2B = 80 B (16B aligned)
    constexpr int LDK = DC + 8;   // 40 x 2B = 80 B (16B aligned)
    constexpr int TDC = DC / kFragSize;
    constexpr int D_CHUNKS = D / DC;
    constexpr int Q_ELEMS = GQA * (DC / 8);    // 32 uint4s -> 1 per lane!
    constexpr int K_ELEMS = BK * (DC / 8);     // 256 uint4s -> 8 per lane!
    constexpr int QPT = Q_ELEMS / 32;          // 1
    constexpr int KPT = K_ELEMS / 32;          // 8

    threadgroup uint4 Qs_u4[2][GQA * (LDQ / 8)];
    threadgroup uint4 Ks_u4[2][BK * (LDK / 8)];
    threadgroup int selected_pos[BK];
    threadgroup T* Qs0 = reinterpret_cast<threadgroup T*>(Qs_u4[0]);
    threadgroup T* Qs1 = reinterpret_cast<threadgroup T*>(Qs_u4[1]);
    threadgroup T* Ks0 = reinterpret_cast<threadgroup T*>(Ks_u4[0]);
    threadgroup T* Ks1 = reinterpret_cast<threadgroup T*>(Ks_u4[1]);

    bool any_valid = false;
    QSA_PRAGMA_UNROLL
    for (int k = lane; k < BK; k += 32) {
        const int slot = topk_off + k;
        int k_pos = -1;
        if (slot < k_sel_toks) {
            const int block_slot = slot / comp;
            const int raw_block = selected[topk_row + size_t(block_slot)];
            if (raw_block >= 0 && raw_block < complete_blocks) {
                const long candidate = long(raw_block) * long(comp) + long(slot % comp);
                if (candidate < long(kL) && candidate <= long(q_abs)) {
                    k_pos = int(candidate);
                }
            }
        } else if (slot < selected_tokens) {
            const int candidate = complete_blocks * comp + (slot - k_sel_toks);
            if (candidate < int(kL) && candidate <= q_abs) {
                k_pos = candidate;
            }
        }
        selected_pos[k] = k_pos;
        if (k_pos >= 0) any_valid = true;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    Stile.clear();
    if (metal::simd_any(any_valid)) {
        uint4 qw[QPT];
        uint4 kw[KPT];
        for (int dchunk = -1; dchunk < D_CHUNKS; ++dchunk) {
            const int buf = dchunk & 1;
            threadgroup T* Qs = (buf == 0) ? Qs0 : Qs1;
            threadgroup T* Ks = (buf == 0) ? Ks0 : Ks1;
            if (dchunk >= 0) {
                QSA_PRAGMA_UNROLL
                for (int i = 0; i < QPT; ++i) {
                    const int elem = lane + i * 32;
                    const int h = elem / (DC / 8);
                    const int d8 = elem - h * (DC / 8);
                    *(reinterpret_cast<threadgroup uint4*>(Qs + h * LDQ) + d8) = qw[i];
                }
                QSA_PRAGMA_UNROLL
                for (int i = 0; i < KPT; ++i) {
                    const int elem = lane + i * 32;
                    const int k = elem / (DC / 8);
                    const int d8 = elem - k * (DC / 8);
                    *(reinterpret_cast<threadgroup uint4*>(Ks + k * LDK) + d8) = kw[i];
                }
            }
            if (dchunk + 1 < D_CHUNKS) {
                const int nbase = (dchunk + 1) * DC;
                QSA_PRAGMA_UNROLL
                for (int i = 0; i < QPT; ++i) {
                    const int elem = lane + i * 32;
                    const int h = elem / (DC / 8);
                    const int d8 = elem - h * (DC / 8);
                    qw[i] = qsa_load_u4_16bit<T>(
                        q_base + size_t(h) * q_head_stride + size_t(nbase + d8 * 8));
                }
                QSA_PRAGMA_UNROLL
                for (int i = 0; i < KPT; ++i) {
                    const int elem = lane + i * 32;
                    const int k = elem / (DC / 8);
                    const int d8 = elem - k * (DC / 8);
                    const int kp = selected_pos[k];
                    kw[i] = (kp >= 0)
                        ? qsa_load_u4_16bit<T>(k_base + size_t(kp) * size_t(D) + size_t(nbase + d8 * 8))
                        : uint4(0u);
                }
            }
            if (dchunk < 0) continue;
            simdgroup_barrier(mem_flags::mem_threadgroup);
            QSA_PRAGMA_UNROLL
            for (short dd = 0; dd < TDC; ++dd) {
                Qtile.template load<T, 1, 1, LDQ, 1>(&Qs[sm * LDQ + sn + dd * kFragSize]);
                Ktile.template load<T, 1, 1, 1, LDK>(&Ks[sn * LDK + sm + dd * kFragSize]);
                qsa_tile_matmad<float, 1, TK, 1>(Stile, Qtile, Ktile, Stile);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
        """
    else:
        # Single-buffered DC=32 for FP32 (Qs: 1,152 B + Ks: 9,216 B + sel: 256 B = 10.4 KB).
        body = r"""
    constexpr int DC = 32;
    constexpr int LDQ = DC + 4;   // 36 x 4B = 144 B (16B aligned)
    constexpr int LDK = DC + 4;   // 36 x 4B = 144 B (16B aligned)
    constexpr int TDC = DC / kFragSize;
    constexpr int D_CHUNKS = D / DC;

    threadgroup float Qs[GQA * LDQ];
    threadgroup float Ks[BK * LDK];
    threadgroup int selected_pos[BK];

    bool any_valid = false;
    QSA_PRAGMA_UNROLL
    for (int k = lane; k < BK; k += 32) {
        const int slot = topk_off + k;
        int k_pos = -1;
        if (slot < k_sel_toks) {
            const int block_slot = slot / comp;
            const int raw_block = selected[topk_row + size_t(block_slot)];
            if (raw_block >= 0 && raw_block < complete_blocks) {
                const long candidate = long(raw_block) * long(comp) + long(slot % comp);
                if (candidate < long(kL) && candidate <= long(q_abs)) {
                    k_pos = int(candidate);
                }
            }
        } else if (slot < selected_tokens) {
            const int candidate = complete_blocks * comp + (slot - k_sel_toks);
            if (candidate < int(kL) && candidate <= q_abs) {
                k_pos = candidate;
            }
        }
        selected_pos[k] = k_pos;
        if (k_pos >= 0) any_valid = true;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    Stile.clear();
    if (metal::simd_any(any_valid)) {
        for (int dchunk = 0; dchunk < D_CHUNKS; ++dchunk) {
            const int dbase = dchunk * DC;
            for (int p = lane; p < GQA * (DC / 8); p += 32) {
                const int h = p / (DC / 8);
                const int d8 = (p - h * (DC / 8)) * 8;
                qsa_copy8_dev_to_tg<float>(
                    q_base + size_t(h) * q_head_stride + size_t(dbase + d8),
                    Qs + h * LDQ + d8);
            }
            for (int p = lane; p < BK * (DC / 8); p += 32) {
                const int k = p / (DC / 8);
                const int d8 = (p - k * (DC / 8)) * 8;
                const int kp = selected_pos[k];
                if (kp >= 0) {
                    qsa_copy8_dev_to_tg<float>(
                        k_base + size_t(kp) * size_t(D) + size_t(dbase + d8),
                        Ks + k * LDK + d8);
                } else {
                    qsa_zero8_tg<float>(Ks + k * LDK + d8);
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            QSA_PRAGMA_UNROLL
            for (short dd = 0; dd < TDC; ++dd) {
                Qtile.template load<float, 1, 1, LDQ, 1>(&Qs[sm * LDQ + sn + dd * kFragSize]);
                Ktile.template load<float, 1, 1, 1, LDK>(&Ks[sn * LDK + sm + dd * kFragSize]);
                qsa_tile_matmad<float, 1, TK, 1>(Stile, Qtile, Ktile, Stile);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
        """

    return f"""
    constexpr int GQA = 8;
    constexpr int D = 256;
    constexpr int BK = 64;
    constexpr short kFragSize = 8;
    constexpr int TK = BK / kFragSize;

    const uint simd_lane_id = thread_index_in_simdgroup;
    const uint3 tid = threadgroup_position_in_grid;
    const uint qL = uint(queries_shape[2]);
    const uint kv_heads = uint(keys_shape[1]);
    const uint kL = uint(keys_shape[2]);
    const int past_len = params[0];
    const int k_sel = params[1];
    const int comp = params[2];
    const int n_tiles = params[3];
    if (tid.x >= qL || tid.y >= kv_heads || int(tid.z) >= n_tiles) return;

    const int lane = int(simd_lane_id);
    const int q_pos = int(tid.x);
    const int kv_head = int(tid.y);
    const int ktile = int(tid.z);
    const int topk_off = ktile * BK;

    const int q_abs = past_len + q_pos;
    const int complete_blocks = (q_abs + 1) / comp;
    const int k_sel_toks = k_sel * comp;
    const int selected_tokens = k_sel_toks + (comp - 1);

    const size_t q_head_stride = size_t(qL) * size_t(D);
    const device T* q_base = queries
        + size_t(kv_head * GQA) * q_head_stride
        + size_t(q_pos) * size_t(D);
    const device T* k_base = keys + size_t(kv_head) * size_t(kL) * size_t(D);
    const size_t topk_row = size_t(q_pos) * size_t(k_sel);

    using Frag = QsaBaseMMAFrag<float>;
    QsaMMATile<float, 1, 1> Qtile;
    QsaMMATile<float, 1, TK> Ktile;
    QsaMMATile<float, 1, TK> Stile;
    const short2 simd_coord = Frag::get_coord(ushort(simd_lane_id));
    const short sm = simd_coord.y;
    const short sn = simd_coord.x;

    {body}

    const int padded_tokens = n_tiles * BK;
    device float* dst = output
        + ((size_t(q_pos) * size_t(kv_heads) + size_t(kv_head)) * size_t(GQA) + size_t(sm))
            * size_t(padded_tokens)
        + size_t(topk_off + sn);
    Stile.template store_safe<float, 1, 1>(dst, padded_tokens, short2(BK - sn, GQA - sm));
"""


def _make_parallel_pv_source(is_16bit: bool) -> str:
    """Launch 2: WM=1 (32 threads/TG) ordered multi-partition PV reading contiguous V directly."""
    if is_16bit:
        # Double-buffered selected_pos[2][64] (512 B) + KVs[2][64 * (DC+8)]:
        #   OPARTS=16 (DC=16, LDV=24): 512 + 6,144 = 6,656 B (6.5 KB)
        #   OPARTS=32 (DC=8,  LDV=16): 512 + 4,096 = 4,608 B (4.5 KB)
        #   OPARTS=8  (DC=32, LDV=40): 512 + 10,240 = 10,752 B (10.5 KB)
        body = r"""
    constexpr int LDV = DC + 8;
    constexpr int V_ELEMS = BK * (DC / 8);
    constexpr int VPT = (V_ELEMS + 31) / 32;

    threadgroup int selected_pos[2][BK];
    threadgroup uint4 KVs_u4[2][BK * (LDV / 8)];
    threadgroup T* KVs0 = reinterpret_cast<threadgroup T*>(KVs_u4[0]);
    threadgroup T* KVs1 = reinterpret_cast<threadgroup T*>(KVs_u4[1]);

    QsaMMATile<float, 1, TK> Snext;
    uint4 vnext[VPT];

    for (int ktile = -1; ktile < n_tiles; ++ktile) {
        const int buf = ktile & 1;
        const int next_buf = (ktile + 1) & 1;
        const int topk_off = ktile * BK;
        threadgroup T* KVs_cur = (buf == 0) ? KVs0 : KVs1;

        if (ktile >= 0) {
            QSA_PRAGMA_UNROLL
            for (int i = 0; i < VPT; ++i) {
                const int elem = lane + i * 32;
                if (elem < V_ELEMS) {
                    const int k = elem / (DC / 8);
                    const int d8 = elem - k * (DC / 8);
                    *(reinterpret_cast<threadgroup uint4*>(KVs_cur + k * LDV) + d8) = vnext[i];
                }
            }
            QSA_PRAGMA_UNROLL
            for (short i = 0; i < decltype(Stile)::kNumFrags; ++i) {
                Stile.val_frags[i] = Snext.val_frags[i];
            }
        }
        if (ktile + 1 < n_tiles) {
            QSA_PRAGMA_UNROLL
            for (int k = lane; k < BK; k += 32) {
                const int slot = topk_off + BK + k;
                int k_pos = -1;
                if (slot < k_sel_toks) {
                    const int block_slot = slot / comp;
                    const int raw_block = selected[topk_row + size_t(block_slot)];
                    if (raw_block >= 0 && raw_block < complete_blocks) {
                        const long candidate = long(raw_block) * long(comp) + long(slot % comp);
                        if (candidate < long(kL) && candidate <= long(q_abs)) {
                            k_pos = int(candidate);
                        }
                    }
                } else if (slot < selected_tokens) {
                    const int candidate = complete_blocks * comp + (slot - k_sel_toks);
                    if (candidate < int(kL) && candidate <= q_abs) {
                        k_pos = candidate;
                    }
                }
                selected_pos[next_buf][k] = k_pos;
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        if (ktile + 1 < n_tiles) {
            const int next_off = topk_off + BK;
            QSA_PRAGMA_UNROLL
            for (int i = 0; i < VPT; ++i) {
                const int elem = lane + i * 32;
                uint4 word = uint4(0u);
                if (elem < V_ELEMS) {
                    const int k = elem / (DC / 8);
                    const int d8 = elem - k * (DC / 8);
                    const int kp = selected_pos[next_buf][k];
                    if (kp >= 0) {
                        word = qsa_load_u4_16bit<T>(
                            v_base + size_t(kp) * size_t(D) + size_t(dbase + d8 * 8));
                    }
                }
                vnext[i] = word;
            }
            const device float* src = score_row + size_t(next_off);
            QSA_PRAGMA_UNROLL
            for (short j = 0; j < TK; ++j) {
                Frag::load(Snext.frag_at(0, j), src + j * kFragSize, padded_tokens, 1);
            }
        }
        if (ktile < 0) continue;

        const bool my_v = (selected_pos[buf][lane] >= 0) || (selected_pos[buf][lane + 32] >= 0);
        if (metal::simd_any(my_v)) {
            QSA_PRAGMA_UNROLL
            for (short i = 0; i < decltype(Stile)::kElemsPerTile; ++i) {
                Stile.elems()[i] *= scale_log2;
            }
            QSA_PRAGMA_UNROLL
            for (short j = 0; j < decltype(Stile)::kTileCols; ++j) {
                const short col_pos = sn + j * 8;
                QSA_PRAGMA_UNROLL
                for (short e = 0; e < 2; ++e) {
                    if (selected_pos[buf][col_pos + e] < 0) {
                        Stile.frag_at(0, j)[e] = -INFINITY;
                    }
                }
            }
            float new_max[1] = { max_score[0] };
            Stile.template row_reduce<QsaMaxOp>(new_max);
            Stile.template row_bin_op<QsaExpSubOp>(new_max);
            float factor[1] = { metal::fast::exp2(max_score[0] - new_max[0]) };
            max_score[0] = new_max[0];
            float sum_score_tmp[1] = { 0.0f };
            Stile.template row_reduce<QsaSumOp>(sum_score_tmp);
            sum_score[0] = sum_score[0] * factor[0] + sum_score_tmp[0];
            Otile.template row_bin_op<QsaMulOp>(factor);

            QSA_PRAGMA_UNROLL
            for (short id = 0; id < TDC; ++id) {
                QSA_PRAGMA_UNROLL
                for (short ik = 0; ik < TK; ++ik) {
                    Vtile.template load<T, 1, 1, LDV, 1>(
                        &KVs_cur[(sm + ik * kFragSize) * LDV + sn + id * kFragSize]);
                    Frag::mma(
                        Otile.frag_at(0, id),
                        Stile.frag_at(0, ik),
                        Vtile.frag_at(0, 0),
                        Otile.frag_at(0, id));
                }
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
        """
    else:
        # Single-buffered FP32 ordered PV (OPARTS=16 -> DC=16, LDV=20 -> 5.4 KB TG SRAM).
        body = r"""
    constexpr int LDV = DC + 4;
    threadgroup int selected_pos[BK];
    threadgroup float KVs[BK * LDV];

    for (int ktile = 0; ktile < n_tiles; ++ktile) {
        const int topk_off = ktile * BK;
        bool any_v = false;
        QSA_PRAGMA_UNROLL
        for (int k = lane; k < BK; k += 32) {
            const int slot = topk_off + k;
            int k_pos = -1;
            if (slot < k_sel_toks) {
                const int block_slot = slot / comp;
                const int raw_block = selected[topk_row + size_t(block_slot)];
                if (raw_block >= 0 && raw_block < complete_blocks) {
                    const long candidate = long(raw_block) * long(comp) + long(slot % comp);
                    if (candidate < long(kL) && candidate <= long(q_abs)) {
                        k_pos = int(candidate);
                    }
                }
            } else if (slot < selected_tokens) {
                const int candidate = complete_blocks * comp + (slot - k_sel_toks);
                if (candidate < int(kL) && candidate <= q_abs) {
                    k_pos = candidate;
                }
            }
            selected_pos[k] = k_pos;
            if (k_pos >= 0) any_v = true;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (!metal::simd_any(any_v)) {
            simdgroup_barrier(mem_flags::mem_threadgroup);
            continue;
        }

        for (int p = lane; p < BK * (DC / 8); p += 32) {
            const int k = p / (DC / 8);
            const int d8 = (p - k * (DC / 8)) * 8;
            const int kp = selected_pos[k];
            if (kp >= 0) {
                qsa_copy8_dev_to_tg<float>(
                    v_base + size_t(kp) * size_t(D) + size_t(dbase + d8),
                    KVs + k * LDV + d8);
            } else {
                qsa_zero8_tg<float>(KVs + k * LDV + d8);
            }
        }
        const device float* src = score_row + size_t(topk_off);
        QSA_PRAGMA_UNROLL
        for (short j = 0; j < TK; ++j) {
            Frag::load(Stile.frag_at(0, j), src + j * kFragSize, padded_tokens, 1);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        QSA_PRAGMA_UNROLL
        for (short i = 0; i < decltype(Stile)::kElemsPerTile; ++i) {
            Stile.elems()[i] *= scale_log2;
        }
        QSA_PRAGMA_UNROLL
        for (short j = 0; j < decltype(Stile)::kTileCols; ++j) {
            const short col_pos = sn + j * 8;
            QSA_PRAGMA_UNROLL
            for (short e = 0; e < 2; ++e) {
                if (selected_pos[col_pos + e] < 0) {
                    Stile.frag_at(0, j)[e] = -INFINITY;
                }
            }
        }
        float new_max[1] = { max_score[0] };
        Stile.template row_reduce<QsaMaxOp>(new_max);
        Stile.template row_bin_op<QsaExpSubOp>(new_max);
        float factor[1] = { metal::fast::exp2(max_score[0] - new_max[0]) };
        max_score[0] = new_max[0];
        float sum_score_tmp[1] = { 0.0f };
        Stile.template row_reduce<QsaSumOp>(sum_score_tmp);
        sum_score[0] = sum_score[0] * factor[0] + sum_score_tmp[0];
        Otile.template row_bin_op<QsaMulOp>(factor);

        QSA_PRAGMA_UNROLL
        for (short id = 0; id < TDC; ++id) {
            QSA_PRAGMA_UNROLL
            for (short ik = 0; ik < TK; ++ik) {
                Vtile.template load<float, 1, 1, LDV, 1>(
                    &KVs[(sm + ik * kFragSize) * LDV + sn + id * kFragSize]);
                Frag::mma(
                    Otile.frag_at(0, id),
                    Stile.frag_at(0, ik),
                    Vtile.frag_at(0, 0),
                    Otile.frag_at(0, id));
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
        """

    return f"""
    constexpr int GQA = 8;
    constexpr int D = 256;
    constexpr int BK = 64;
    constexpr short kFragSize = 8;
    constexpr int TK = BK / kFragSize;
    constexpr int TDC = DC / kFragSize;

    const uint simd_lane_id = thread_index_in_simdgroup;
    const uint3 tid = threadgroup_position_in_grid;
    const uint qL = uint(queries_shape[2]);
    const uint kv_heads = uint(values_shape[1]);
    const uint kL = uint(values_shape[2]);
    if (tid.x >= qL || tid.y >= kv_heads || tid.z >= uint(OPARTS)) return;

    const int past_len = params[0];
    const int k_sel = params[1];
    const int comp = params[2];
    const int n_tiles = params[3];
    const int padded_tokens = n_tiles * BK;
    const float scale_log2 = scale_arr[0];

    const int lane = int(simd_lane_id);
    const int q_pos = int(tid.x);
    const int kv_head = int(tid.y);
    const int dbase = int(tid.z) * DC;

    const int q_abs = past_len + q_pos;
    const int complete_blocks = (q_abs + 1) / comp;
    const int k_sel_toks = k_sel * comp;
    const int selected_tokens = k_sel_toks + (comp - 1);

    using Frag = QsaBaseMMAFrag<float>;
    QsaMMATile<float, 1, TK> Stile;
    QsaMMATile<float, 1, 1> Vtile;
    QsaMMATile<float, 1, TDC> Otile;
    Otile.clear();

    const short2 simd_coord = Frag::get_coord(ushort(simd_lane_id));
    const short sm = simd_coord.y;
    const short sn = simd_coord.x;

    float max_score[1] = {{ qsa_neg_flt_max() }};
    float sum_score[1] = {{ 0.0f }};

    const int query_head_base = kv_head * GQA;
    const device T* v_base = values + size_t(kv_head) * size_t(kL) * size_t(D);
    const size_t topk_row = size_t(q_pos) * size_t(k_sel);
    const device float* score_row = score_bank
        + ((size_t(q_pos) * size_t(kv_heads) + size_t(kv_head)) * size_t(GQA) + size_t(sm))
            * size_t(padded_tokens)
        + size_t(sn);

    {body}

    if (sum_score[0] == 0.0f) sum_score[0] = 1.0f;
    Otile.template row_bin_op<QsaDivOp>(sum_score);
    const int o_ld = int(qL) * D;
    device T* out = output
        + size_t(query_head_base + sm) * size_t(o_ld)
        + size_t(q_pos) * size_t(D)
        + size_t(dbase + sn);
    Otile.template store_safe<T, 1, 1>(out, o_ld, short2(DC - sn, GQA - sm));
"""


@functools.lru_cache(maxsize=None)
def _get_parallel_qk_kernel(is_16bit: bool):
    tag = "16b" if is_16bit else "f32"
    return mx.fast.metal_kernel(
        name=f"coastline_qwen4_parallel_qk_scores_gqa8_{tag}",
        input_names=["queries", "keys", "selected", "params"],
        output_names=["output"],
        source=_make_parallel_qk_source(is_16bit),
        header=_QSA_MMA_HEADER,
        ensure_row_contiguous=True,
    )


@functools.lru_cache(maxsize=None)
def _get_parallel_pv_kernel(is_16bit: bool):
    tag = "16b" if is_16bit else "f32"
    return mx.fast.metal_kernel(
        name=f"coastline_qwen4_ordered_pv_gqa8_{tag}",
        input_names=["queries", "values", "selected", "score_bank", "params", "scale_arr"],
        output_names=["output"],
        source=_make_parallel_pv_source(is_16bit),
        header=_QSA_MMA_HEADER,
        ensure_row_contiguous=True,
    )


def qwen4_qsa_sparse_decode_parallel(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    top_blocks: mx.array,
    past_len: int,
    scale: float,
    compress_ratio: int = 4,
    *,
    value_partitions: Optional[int] = None,
) -> mx.array:
    """2-launch parallel-QK + ordered-PV GQA=8 sparse decode/verify over contiguous KV.

    Uses `WM=1` (32 threads/TG, zero idle SG waste on GQA=8) and `COMPACT_KV=false`
    (reads contiguous `[1, kvH, kL, 256]` KV directly via `selected_pos`, zero gather copy):
      - Launch 1 (`scores`): `n_tiles`-way parallel QK (`33` tiles for 512 blocks + 3 tail,
        `11.5 KB` TG SRAM on BF16/FP16) -> compact FP32 `score_bank [qL, kvH, 8, n_tiles*64]`.
      - Launch 2 (`values`): `OPARTS` (`16` default, `8/16/32` supported) parallel output-dim
        partitions walking all tiles in exact chronological order with `exp2` online softmax +
        `8x8` MMA (`6.5 KB` TG SRAM at `OPARTS=16`, zero split-K drift).
    """
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4 or int(q.shape[0]) != 1:
        raise ValueError(
            f"qwen4_qsa_sparse_decode_parallel expects B=1 4D tensors, got q={q.shape}, k={k.shape}, v={v.shape}"
        )
    h_q = int(q.shape[1])
    q_len = int(q.shape[2])
    d = int(q.shape[3])
    h_kv = int(k.shape[1])
    k_len = int(k.shape[2])
    if d != 256 or h_q != h_kv * 8 or tuple(int(s) for s in v.shape) != tuple(int(s) for s in k.shape):
        raise ValueError(
            f"qwen4_qsa_sparse_decode_parallel requires GQA=8 & D=256, got q={q.shape}, k={k.shape}, v={v.shape}"
        )
    if int(k.shape[0]) != 1 or int(k.shape[3]) != 256:
        raise ValueError(f"Expected k/v shape (1, {h_kv}, kL, 256), got {k.shape}")

    comp = int(compress_ratio)
    past = int(past_len)
    if comp < 1 or past < 0 or past + q_len > k_len:
        raise ValueError(f"Invalid past_len={past}, qL={q_len}, kL={k_len}, compress_ratio={comp}")
    if q_len == 0:
        return mx.zeros((1, h_q, 0, d), dtype=q.dtype)

    tb_2d, k_sel = _normalize_top_blocks(top_blocks, q_len)
    if (
        not qwen4_qsa_parallel_decode_enabled()
        or q.dtype not in (mx.bfloat16, mx.float16, mx.float32)
        or k.dtype != q.dtype
        or v.dtype != q.dtype
    ):
        return _reference_sparse_qsa_sdpa(q, k, v, tb_2d, past, scale, comp)

    oparts = _resolve_value_partitions(value_partitions)
    dc = d // oparts  # 16 for OPARTS=16, 8 for OPARTS=32, 32 for OPARTS=8
    selected_tokens = max(1, k_sel * comp + (comp - 1))
    n_tiles = (selected_tokens + 63) // 64
    padded_tokens = n_tiles * 64
    params = _get_i32_params(past, k_sel, comp, n_tiles)
    scale_log2 = float(scale) * (1.0 / math.log(2.0))
    is_16bit = q.dtype in (mx.bfloat16, mx.float16)

    qk_kernel = _get_parallel_qk_kernel(is_16bit)
    score_bank = qk_kernel(
        inputs=[q, k, tb_2d, params],
        template=[("T", q.dtype)],
        output_shapes=[(q_len, h_kv, 8, padded_tokens)],
        output_dtypes=[mx.float32],
        grid=(q_len * 32, h_kv, n_tiles),
        threadgroup=(32, 1, 1),
    )[0]

    pv_kernel = _get_parallel_pv_kernel(is_16bit)
    return pv_kernel(
        inputs=[q, v, tb_2d, score_bank, params, _get_f32_buf(scale_log2)],
        template=[("T", q.dtype), ("DC", dc), ("OPARTS", oparts)],
        output_shapes=[(1, h_q, q_len, d)],
        output_dtypes=[q.dtype],
        grid=(q_len * 32, h_kv, oparts),
        threadgroup=(32, 1, 1),
    )[0]


# ==============================================================================
# 6. Wave 2.5: Contiguous Direct Vector SDPA + Optional Fused Sigmoid Gate
# ==============================================================================


def _make_direct_vector_sdpa_source(is_16bit: bool, has_tree: bool = False) -> str:
    """Contiguous D=256 vector SDPA with HPT=1/2, UNR=2, BDP=33 padded transpose & optional gate/tree."""
    if is_16bit:
        if has_tree:
            unr_load_and_score = r"""
            bool vis[UNR];
            uint4 kp[UNR];
            uint4 vp[UNR];
            QSA_PRAGMA_UNROLL
            for (int u = 0; u < UNR; ++u) {
                const int tpos = i + BN * u;
                const bool v_u = (tpos < past_len)
                    || ((uint(tpos - past_len) < 32u) && (((q_tmask >> uint(tpos - past_len)) & 1u) != 0u));
                vis[u] = v_u;
                if (v_u) {
                    const size_t off = size_t(tpos) * size_t(D);
                    kp[u] = qsa_load_u4_16bit<T>(k_head + off);
                    vp[u] = qsa_load_u4_16bit<T>(v_head + off);
                }
            }
            float sc[UNR][HPT];
            QSA_PRAGMA_UNROLL
            for (int u = 0; u < UNR; ++u) {
                if (vis[u]) {
                    qsa_unpack8_16bit<T>(kp[u], kv);
                    QSA_PRAGMA_UNROLL
                    for (int h = 0; h < HPT; ++h) {
                        float score = 0.0f;
                        QSA_PRAGMA_UNROLL
                        for (int j = 0; j < 8; ++j) {
                            score = metal::fma(qv[h][j], kv[j], score);
                        }
                        sc[u][h] = metal::simd_sum(score);
                    }
                }
            }
            QSA_PRAGMA_UNROLL
            for (int u = 0; u < UNR; ++u) {
                if (vis[u]) {
                    qsa_unpack8_16bit<T>(vp[u], vv);
                    QSA_PRAGMA_UNROLL
                    for (int h = 0; h < HPT; ++h) {
                        const float score = sc[u][h];
                        const float new_max = metal::max(max_score[h], score);
                        const float factor = metal::fast::exp(max_score[h] - new_max);
                        const float exp_score = metal::fast::exp(score - new_max);
                        max_score[h] = new_max;
                        sum_exp_score[h] = sum_exp_score[h] * factor + exp_score;
                        QSA_PRAGMA_UNROLL
                        for (int j = 0; j < 8; ++j) {
                            o[h][j] = metal::fma(o[h][j], factor, exp_score * vv[j]);
                        }
                    }
                }
            }
        """
        else:
            unr_load_and_score = r"""
            uint4 kp[UNR];
            uint4 vp[UNR];
            QSA_PRAGMA_UNROLL
            for (int u = 0; u < UNR; ++u) {
                const size_t off = size_t(i + BN * u) * size_t(D);
                kp[u] = qsa_load_u4_16bit<T>(k_head + off);
                vp[u] = qsa_load_u4_16bit<T>(v_head + off);
            }
            float sc[UNR][HPT];
            QSA_PRAGMA_UNROLL
            for (int u = 0; u < UNR; ++u) {
                qsa_unpack8_16bit<T>(kp[u], kv);
                QSA_PRAGMA_UNROLL
                for (int h = 0; h < HPT; ++h) {
                    float score = 0.0f;
                    QSA_PRAGMA_UNROLL
                    for (int j = 0; j < 8; ++j) {
                        score = metal::fma(qv[h][j], kv[j], score);
                    }
                    sc[u][h] = metal::simd_sum(score);
                }
            }
            QSA_PRAGMA_UNROLL
            for (int u = 0; u < UNR; ++u) {
                qsa_unpack8_16bit<T>(vp[u], vv);
                QSA_PRAGMA_UNROLL
                for (int h = 0; h < HPT; ++h) {
                    const float score = sc[u][h];
                    const float new_max = metal::max(max_score[h], score);
                    const float factor = metal::fast::exp(max_score[h] - new_max);
                    const float exp_score = metal::fast::exp(score - new_max);
                    max_score[h] = new_max;
                    sum_exp_score[h] = sum_exp_score[h] * factor + exp_score;
                    QSA_PRAGMA_UNROLL
                    for (int j = 0; j < 8; ++j) {
                        o[h][j] = metal::fma(o[h][j], factor, exp_score * vv[j]);
                    }
                }
            }
        """
    else:
        if has_tree:
            unr_load_and_score = r"""
            bool vis[UNR];
            float kp[UNR][8];
            float vp[UNR][8];
            QSA_PRAGMA_UNROLL
            for (int u = 0; u < UNR; ++u) {
                const int tpos = i + BN * u;
                const bool v_u = (tpos < past_len)
                    || ((uint(tpos - past_len) < 32u) && (((q_tmask >> uint(tpos - past_len)) & 1u) != 0u));
                vis[u] = v_u;
                if (v_u) {
                    const size_t off = size_t(tpos) * size_t(D);
                    qsa_load8_f32<T>(k_head + off, kp[u]);
                    qsa_load8_f32<T>(v_head + off, vp[u]);
                }
            }
            float sc[UNR][HPT];
            QSA_PRAGMA_UNROLL
            for (int u = 0; u < UNR; ++u) {
                if (vis[u]) {
                    QSA_PRAGMA_UNROLL
                    for (int h = 0; h < HPT; ++h) {
                        float score = 0.0f;
                        QSA_PRAGMA_UNROLL
                        for (int j = 0; j < 8; ++j) {
                            score = metal::fma(qv[h][j], kp[u][j], score);
                        }
                        sc[u][h] = metal::simd_sum(score);
                    }
                }
            }
            QSA_PRAGMA_UNROLL
            for (int u = 0; u < UNR; ++u) {
                if (vis[u]) {
                    QSA_PRAGMA_UNROLL
                    for (int h = 0; h < HPT; ++h) {
                        const float score = sc[u][h];
                        const float new_max = metal::max(max_score[h], score);
                        const float factor = metal::fast::exp(max_score[h] - new_max);
                        const float exp_score = metal::fast::exp(score - new_max);
                        max_score[h] = new_max;
                        sum_exp_score[h] = sum_exp_score[h] * factor + exp_score;
                        QSA_PRAGMA_UNROLL
                        for (int j = 0; j < 8; ++j) {
                            o[h][j] = metal::fma(o[h][j], factor, exp_score * vp[u][j]);
                        }
                    }
                }
            }
        """
        else:
            unr_load_and_score = r"""
            float kp[UNR][8];
            float vp[UNR][8];
            QSA_PRAGMA_UNROLL
            for (int u = 0; u < UNR; ++u) {
                const size_t off = size_t(i + BN * u) * size_t(D);
                qsa_load8_f32<T>(k_head + off, kp[u]);
                qsa_load8_f32<T>(v_head + off, vp[u]);
            }
            float sc[UNR][HPT];
            QSA_PRAGMA_UNROLL
            for (int u = 0; u < UNR; ++u) {
                QSA_PRAGMA_UNROLL
                for (int h = 0; h < HPT; ++h) {
                    float score = 0.0f;
                    QSA_PRAGMA_UNROLL
                    for (int j = 0; j < 8; ++j) {
                        score = metal::fma(qv[h][j], kp[u][j], score);
                    }
                    sc[u][h] = metal::simd_sum(score);
                }
            }
            QSA_PRAGMA_UNROLL
            for (int u = 0; u < UNR; ++u) {
                QSA_PRAGMA_UNROLL
                for (int h = 0; h < HPT; ++h) {
                    const float score = sc[u][h];
                    const float new_max = metal::max(max_score[h], score);
                    const float factor = metal::fast::exp(max_score[h] - new_max);
                    const float exp_score = metal::fast::exp(score - new_max);
                    max_score[h] = new_max;
                    sum_exp_score[h] = sum_exp_score[h] * factor + exp_score;
                    QSA_PRAGMA_UNROLL
                    for (int j = 0; j < 8; ++j) {
                        o[h][j] = metal::fma(o[h][j], factor, exp_score * vp[u][j]);
                    }
                }
            }
        """

    tree_mask_decl = "const uint q_tmask = tree_mask[q_seq_idx];" if has_tree else ""
    tree_scalar_skip = (
        "if (i >= past_len && ((uint(i - past_len) >= 32u) || (((q_tmask >> uint(i - past_len)) & 1u) == 0u))) { continue; }"
        if has_tree
        else ""
    )

    return f"""
    constexpr int BN = 16;
    constexpr int BD = 32;
    constexpr int D = 256;
    constexpr int BNP = BN + 1;
    constexpr int RB = (HPT == 1) ? 4 : 6;

    // Padded bank-conflict-free transpose buffers (512 threads = 16 SGs, fits M1 Pro G13!):
    //   HPT=1 (RB=4):  8.7 KB TG SRAM, 3 barriers
    //   HPT=2 (RB=6): 13.0 KB TG SRAM, 5 barriers
    threadgroup float outputs[RB][BD * BNP];
    threadgroup float max_scores[HPT][BN];
    threadgroup float sum_exp_scores[HPT][BN];

    const int hg_idx = int(threadgroup_position_in_grid.x);
    const int q_seq_idx = int(threadgroup_position_in_grid.y);
    const uint simd_gid = simdgroup_index_in_threadgroup; // 0..15
    const uint simd_lid = thread_index_in_simdgroup;      // 0..31

    const int past_len = params[0];
    const int qL = int(q_shape[2]);
    const int kL = int(k_shape[2]);
    const int q_head_base = hg_idx * HPT;
    const int kv_head_idx = q_head_base / GQA;
    const int d0 = int(simd_lid) * 8;
    const int limit = past_len + q_seq_idx + 1;
    {tree_mask_decl}
    const float q_scale = scale_arr[0];
    const int jl = int(simd_lid & 7u);

    // Preload gate values for both 8-dim output chunks owned by this SG (`2*simd_gid + c`).
    float g_pre[2][HPT];
    QSA_PRAGMA_UNROLL
    for (int c = 0; c < 2; ++c) {{
        const int out_d0 = int(simd_gid * 2u + uint(c)) * 8;
        QSA_PRAGMA_UNROLL
        for (int h = 0; h < HPT; ++h) {{
            if (HAS_GATE == 1) {{
                const size_t g_idx =
                    (size_t(q_seq_idx) * size_t(HQ) + size_t(q_head_base + h)) * size_t(D)
                    + size_t(out_d0 + jl);
                g_pre[c][h] = float(gate[g_idx]);
            }} else {{
                g_pre[c][h] = 0.0f;
            }}
        }}
    }}

    float qv[HPT][8];
    float o[HPT][8];
    float max_score[HPT];
    float sum_exp_score[HPT];
    QSA_PRAGMA_UNROLL
    for (int h = 0; h < HPT; ++h) {{
        const device T* qp = q
            + (size_t(q_head_base + h) * size_t(qL) + size_t(q_seq_idx)) * size_t(D)
            + size_t(d0);
        qsa_load8_f32<T>(qp, qv[h]);
        QSA_PRAGMA_UNROLL
        for (int j = 0; j < 8; ++j) {{
            qv[h][j] *= q_scale;
            o[h][j] = 0.0f;
        }}
        max_score[h] = qsa_neg_flt_max();
        sum_exp_score[h] = 0.0f;
    }}

    const device T* k_head = k + size_t(kv_head_idx) * size_t(kL) * size_t(D) + size_t(d0);
    const device T* v_head = v + size_t(kv_head_idx) * size_t(kL) * size_t(D) + size_t(d0);

    float kv[8];
    float vv[8];
    int i = int(simd_gid);
    for (; i + BN * (UNR - 1) < limit; i += BN * UNR) {{
        {unr_load_and_score}
    }}
    for (; i < limit; i += BN) {{
        {tree_scalar_skip}
        const size_t off = size_t(i) * size_t(D);
        qsa_load8_f32<T>(k_head + off, kv);
        qsa_load8_f32<T>(v_head + off, vv);
        QSA_PRAGMA_UNROLL
        for (int h = 0; h < HPT; ++h) {{
            float score = 0.0f;
            QSA_PRAGMA_UNROLL
            for (int j = 0; j < 8; ++j) {{
                score = metal::fma(qv[h][j], kv[j], score);
            }}
            score = metal::simd_sum(score);
            const float new_max = metal::max(max_score[h], score);
            const float factor = metal::fast::exp(max_score[h] - new_max);
            const float exp_score = metal::fast::exp(score - new_max);
            max_score[h] = new_max;
            sum_exp_score[h] = sum_exp_score[h] * factor + exp_score;
            QSA_PRAGMA_UNROLL
            for (int j = 0; j < 8; ++j) {{
                o[h][j] = metal::fma(o[h][j], factor, exp_score * vv[j]);
            }}
        }}
    }}

    // Bank-conflict-free padded multi-bank cross-simdgroup reduction (BN=16, BNP=17).
    constexpr int NV = 8 * HPT;
    constexpr int ROUNDS = (NV + RB - 1) / RB;
    float x[2][HPT][8];
    float factor[HPT];
    float total_sum[HPT];
    QSA_PRAGMA_UNROLL
    for (int r = 0; r < ROUNDS; ++r) {{
        if (r > 0) {{
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }}
        if (r == 0 && simd_lid == 0u) {{
            QSA_PRAGMA_UNROLL
            for (int h = 0; h < HPT; ++h) {{
                max_scores[h][simd_gid] = max_score[h];
                sum_exp_scores[h][simd_gid] = sum_exp_score[h];
            }}
        }}
        QSA_PRAGMA_UNROLL
        for (int b = 0; b < RB; ++b) {{
            const int f = r * RB + b;
            if (f < NV) {{
                outputs[b][simd_lid * BNP + simd_gid] = o[f / 8][f % 8];
            }}
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (r == 0) {{
            QSA_PRAGMA_UNROLL
            for (int h = 0; h < HPT; ++h) {{
                const float ms = (simd_lid < uint(BN)) ? max_scores[h][simd_lid] : qsa_neg_flt_max();
                const float new_max = metal::simd_max(ms);
                factor[h] = (simd_lid < uint(BN)) ? metal::fast::exp(ms - new_max) : 0.0f;
                const float se = (simd_lid < uint(BN)) ? sum_exp_scores[h][simd_lid] : 0.0f;
                total_sum[h] = metal::simd_sum(se * factor[h]);
            }}
        }}
        QSA_PRAGMA_UNROLL
        for (int c = 0; c < 2; ++c) {{
            const uint out_lane = simd_gid * 2u + uint(c);
            QSA_PRAGMA_UNROLL
            for (int b = 0; b < RB; ++b) {{
                const int f = r * RB + b;
                if (f < NV) {{
                    const float ov = (simd_lid < uint(BN)) ? outputs[b][out_lane * BNP + simd_lid] : 0.0f;
                    x[c][f / 8][f % 8] = ov * factor[f / 8];
                }}
            }}
        }}
    }}

    // Multi-lane parallel divide + optional fused sigmoid gate + contiguous store (2 chunks/SG).
    QSA_PRAGMA_UNROLL
    for (int c = 0; c < 2; ++c) {{
        const int out_d0 = int(simd_gid * 2u + uint(c)) * 8;
        QSA_PRAGMA_UNROLL
        for (int h = 0; h < HPT; ++h) {{
            float acc = 0.0f;
            QSA_PRAGMA_UNROLL
            for (int j = 0; j < 8; ++j) {{
                const float total = metal::simd_sum(x[c][h][j]);
                acc = (jl == j) ? total : acc;
            }}
            const float val = (total_sum[h] == 0.0f) ? acc : metal::precise::divide(acc, total_sum[h]);
            if (simd_lid < 8u) {{
                const int qh = q_head_base + h;
                if (HAS_GATE == 1) {{
                    const size_t o_idx =
                        (size_t(q_seq_idx) * size_t(HQ) + size_t(qh)) * size_t(D) + size_t(out_d0 + jl);
                    out[o_idx] = static_cast<T>(val * qsa_sigmoid_f32(g_pre[c][h]));
                }} else {{
                    const size_t o_idx =
                        (size_t(qh) * size_t(qL) + size_t(q_seq_idx)) * size_t(D) + size_t(out_d0 + jl);
                    out[o_idx] = static_cast<T>(val);
                }}
            }}
        }}
    }}
"""


@functools.lru_cache(maxsize=None)
def _get_direct_vector_sdpa_kernel(is_16bit: bool, has_tree: bool = False):
    tag = "16b" if is_16bit else "f32"
    in_names = ["q", "k", "v", "gate", "params", "scale_arr"]
    if has_tree:
        in_names.append("tree_mask")
    return mx.fast.metal_kernel(
        name=f"coastline_qwen4_direct_vector_sdpa_{tag}" + ("_tree" if has_tree else ""),
        input_names=in_names,
        output_names=["out"],
        source=_make_direct_vector_sdpa_source(is_16bit, has_tree=has_tree),
        header=_QSA_IO_HEADER,
        ensure_row_contiguous=True,
    )


def qwen4_direct_vector_sdpa(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    past_len: int,
    scale: float,
    gate: Optional[mx.array] = None,
    *,
    hpt: Optional[int] = None,
    unr: int = 2,
    tree_mask: Optional[Union[mx.array, Sequence[int]]] = None,
) -> mx.array:
    """Contiguous `D=256` vector SDPA for `B=1, 1 <= L_q <= 16` with optional fused sigmoid gate & tree mask.

    Features:
      - Selectable `HPT` query heads per threadgroup (`HPT=1` default at `L_q == 1` to keep
        16 TGs active on 14-core G13; `HPT=2` default at `L_q >= 2` to halve KV bandwidth).
      - `UNR=2` key unrolling (issues `2` K/V loads ahead of scores to hide DRAM latency).
      - `BDP=33` bank-conflict-free padded multi-bank transpose (`RB=4` -> 3 barriers / 17.0 KB
        at `HPT=1`; `RB=6` -> 5 barriers / 25.25 KB at `HPT=2`).
      - Multi-lane parallel divide & store.
      - Optional fused `out * sigmoid(gate)` epilogue writing contiguous `[1, L_q, H_q * 256]`
        directly when `gate` (`[1, L_q, H_q * 256]` or `[1, L_q, H_q, 256]`) is provided.
      - Exact causal masking `j <= past_len + q_idx`, plus optional `[L_q]` 16-bit ancestor
        bitmask `tree_mask` for `tpos >= past_len` (`((tree_mask[q_idx] >> (tpos - past_len)) & 1u) != 0u`).
    """
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4 or int(q.shape[0]) != 1:
        raise ValueError(
            f"qwen4_direct_vector_sdpa expects B=1 4D tensors, got q={q.shape}, k={k.shape}, v={v.shape}"
        )
    h_q = int(q.shape[1])
    l_q = int(q.shape[2])
    d = int(q.shape[3])
    h_kv = int(k.shape[1])
    k_len = int(k.shape[2])
    if d != 256 or h_kv <= 0 or h_q % h_kv != 0:
        raise ValueError(f"Expected D=256 and h_q % h_kv == 0, got q={q.shape}, k={k.shape}")
    if tuple(int(s) for s in v.shape) != tuple(int(s) for s in k.shape) or int(k.shape[0]) != 1 or int(k.shape[3]) != 256:
        raise ValueError(f"Mismatched k/v shapes: k={k.shape}, v={v.shape}")

    past = int(past_len)
    if past < 0 or past + l_q > k_len:
        raise ValueError(f"Invalid past_len={past} for L_q={l_q}, kL={k_len}")

    has_gate = gate is not None
    if gate is not None:
        if gate.ndim == 4 and tuple(int(s) for s in gate.shape) == (1, l_q, h_q, d):
            gate_arg = gate.reshape(1, l_q, h_q * d)
        elif gate.ndim == 3 and tuple(int(s) for s in gate.shape) == (1, l_q, h_q * d):
            gate_arg = gate
        else:
            raise ValueError(
                f"gate must have shape (1, {l_q}, {h_q * d}) or (1, {l_q}, {h_q}, {d}), got {gate.shape}"
            )
    else:
        gate_arg = _get_dummy_gate(q.dtype)

    if l_q == 0:
        return mx.zeros((1, 0, h_q * d) if has_gate else (1, h_q, 0, d), dtype=q.dtype)

    has_tree = tree_mask is not None
    tm_arg = _normalize_tree_mask(tree_mask, l_q) if tree_mask is not None else None

    gqa = h_q // h_kv
    if hpt is None:
        eff_hpt = 2 if (l_q >= 2 and gqa % 2 == 0) else 1
    else:
        eff_hpt = int(hpt)
        if eff_hpt not in (1, 2) or gqa % eff_hpt != 0:
            raise ValueError(f"Invalid hpt={eff_hpt} for GQA={gqa}; must be 1 or 2 dividing GQA")
    eff_unr = int(unr)
    if eff_unr not in (1, 2):
        raise ValueError(f"unr must be 1 or 2, got {eff_unr}")

    if (
        not qwen4_direct_vector_sdpa_enabled()
        or q.dtype not in (mx.bfloat16, mx.float16, mx.float32)
        or k.dtype != q.dtype
        or v.dtype != q.dtype
    ):
        k_use = k[:, :, : past + l_q, :] if past + l_q < k_len else k
        v_use = v[:, :, : past + l_q, :] if past + l_q < k_len else v
        if tm_arg is not None:
            eff_mask: Any = _build_tree_visibility_mask(tm_arg, past, l_q, past + l_q)[None, None, :, :]
        else:
            eff_mask = "causal" if l_q > 1 else None
        out = mx.fast.scaled_dot_product_attention(
            q, k_use, v_use, scale=scale, mask=eff_mask
        )
        if has_gate:
            flat = out.transpose(0, 2, 1, 3).reshape(1, l_q, h_q * d)
            return (flat.astype(mx.float32) * mx.sigmoid(gate_arg.astype(mx.float32))).astype(q.dtype)
        return out

    is_16bit = q.dtype in (mx.bfloat16, mx.float16)
    kernel = _get_direct_vector_sdpa_kernel(is_16bit, has_tree=has_tree)
    out_shape = (1, l_q, h_q * d) if has_gate else (1, h_q, l_q, d)
    k_inputs = [q, k, v, gate_arg, _get_i32_params(past), _get_f32_buf(scale)]
    if tm_arg is not None:
        k_inputs.append(tm_arg)
    return kernel(
        inputs=k_inputs,
        template=[
            ("T", q.dtype),
            ("HQ", h_q),
            ("GQA", gqa),
            ("HPT", eff_hpt),
            ("UNR", eff_unr),
            ("HAS_GATE", 1 if has_gate else 0),
        ],
        output_shapes=[out_shape],
        output_dtypes=[q.dtype],
        grid=(512 * (h_q // eff_hpt), l_q, 1),
        threadgroup=(512, 1, 1),
    )[0]


# ==============================================================================
# 7. K4 Shared-KV GQA=8 BF16/FP16/FP32 Attention (Dense + Sparse + Fused Gate)
# ==============================================================================

_DENSE_GQA8_P1_TEMPLATE = r"""
    constexpr int D = 256;
    const uint kv_h = threadgroup_position_in_grid.y;
    const uint q_sp = threadgroup_position_in_grid.z;
    const uint q_idx = q_sp / uint(SPLITS);
    const uint sp = q_sp % uint(SPLITS);
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint tid = sg * 32u + lane;
    const uint q_h = kv_h * 8u + sg;

    const uint l_q = uint(params[0]);
    const uint k_cap = uint(params[1]);
    const int k_sel = params[2];
    const int past_len = params[3];
    const float scale_log2 = scale_arr[0] * M_LOG2E_F;
__TREE_DECL__

__TG_DECL__

    const device T* qp = q + (size_t(q_h) * size_t(l_q) + size_t(q_idx)) * size_t(D);
    float qv[8];
    float acc[8];
    QSA_PRAGMA_UNROLL
    for (uint c = 0u; c < 8u; ++c) {
        qv[c] = float(qp[c * 32u + lane]);
        acc[c] = 0.0f;
    }
    float m = -INFINITY;
    float l = 0.0f;

    const device T* kh = k + size_t(kv_h) * size_t(k_cap) * size_t(D);
    const device T* vh = v + size_t(kv_h) * size_t(k_cap) * size_t(D);

    // Exact causal boundary for query `q_idx`:
    //   complete blocks: [0 .. complete_blks)
    //   incomplete tail: [complete_blks * COMPRESS .. q_end)
    const int q_end = past_len + int(q_idx) + 1;
__COMPLETE_BLKS__
    const int n_iter = (HAS_SPARSE == 1) ? k_sel : complete_blks;
    const int b_start = (int(sp) * n_iter) / SPLITS;
    const int b_end = ((int(sp) + 1) * n_iter) / SPLITS;
    const size_t blk_base = size_t(q_idx) * size_t(k_sel);

    for (int bi = b_start; bi < b_end; ++bi) {
        const int blk = (HAS_SPARSE == 1) ? top_blocks[blk_base + size_t(bi)] : bi;
        if (blk < 0 || blk >= complete_blks) continue;
        const int base_pos = blk * COMPRESS;

__STAGE_BLK__
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 4-token block online-softmax: 1 `fast::exp2` alpha & 1 accumulator rescale per 4 tokens.
        int t = 0;
        for (; t + 4 <= COMPRESS; t += 4) {
__BLK4_TREE_VIS__
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            QSA_PRAGMA_UNROLL
            for (uint c = 0u; c < 8u; ++c) {
                const uint col = c * 32u + lane;
                d0 = metal::fma(qv[c], float(ks[size_t(t + 0) * 256u + col]), d0);
                d1 = metal::fma(qv[c], float(ks[size_t(t + 1) * 256u + col]), d1);
                d2 = metal::fma(qv[c], float(ks[size_t(t + 2) * 256u + col]), d2);
                d3 = metal::fma(qv[c], float(ks[size_t(t + 3) * 256u + col]), d3);
            }
__BLK4_SOFTMAX__

            QSA_PRAGMA_UNROLL
            for (uint c = 0u; c < 8u; ++c) {
                const uint col = c * 32u + lane;
                float vv = p0 * float(vs[size_t(t + 0) * 256u + col]);
                vv = metal::fma(p1, float(vs[size_t(t + 1) * 256u + col]), vv);
                vv = metal::fma(p2, float(vs[size_t(t + 2) * 256u + col]), vv);
                vv = metal::fma(p3, float(vs[size_t(t + 3) * 256u + col]), vv);
                acc[c] = metal::fma(acc[c], alpha, vv);
            }
        }
        for (; t < COMPRESS; ++t) {
__BLK1_TREE_SKIP__
            float dot = 0.0f;
            QSA_PRAGMA_UNROLL
            for (uint c = 0u; c < 8u; ++c) {
                dot = metal::fma(qv[c], float(ks[size_t(t) * 256u + c * 32u + lane]), dot);
            }
            dot = metal::simd_sum(dot) * scale_log2;
            const float new_m = metal::max(m, dot);
            const float alpha = (l == 0.0f) ? 0.0f : metal::fast::exp2(m - new_m);
            const float pv = metal::fast::exp2(dot - new_m);
            l = l * alpha + pv;
            m = new_m;
            QSA_PRAGMA_UNROLL
            for (uint c = 0u; c < 8u; ++c) {
                acc[c] = metal::fma(acc[c], alpha, pv * float(vs[size_t(t) * 256u + c * 32u + lane]));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Last split handles the exact causal incomplete tail [complete_blks * COMPRESS .. q_end).
__TAIL_BLOCK__

    if (SPLITS == 1) {
        const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
        const uint h_q = uint(q_shape[1]);
        if (HAS_GATE == 1) {
            const size_t out_base = (size_t(q_idx) * size_t(h_q) + size_t(q_h)) * 256u;
            device T* op = out_direct + out_base;
            QSA_PRAGMA_UNROLL
            for (uint c = 0u; c < 8u; ++c) {
                const uint d = c * 32u + lane;
                const float val = acc[c] * inv_l;
                op[d] = static_cast<T>(val * qsa_sigmoid_f32(float(gate[out_base + d])));
            }
        } else {
            device T* op = out_direct + (size_t(q_h) * size_t(l_q) + size_t(q_idx)) * 256u;
            QSA_PRAGMA_UNROLL
            for (uint c = 0u; c < 8u; ++c) {
                const uint d = c * 32u + lane;
                op[d] = static_cast<T>(acc[c] * inv_l);
            }
        }
    } else {
        const size_t slot = (size_t(q_h) * size_t(l_q) + size_t(q_idx)) * size_t(SPLITS) + size_t(sp);
        device float* po = part_o + slot * 256u;
        QSA_PRAGMA_UNROLL
        for (uint c = 0u; c < 8u; ++c) {
            po[c * 32u + lane] = acc[c];
        }
        if (lane == 0u) {
            part_m[slot] = m;
            part_l[slot] = l;
        }
    }
"""

_DENSE_GQA8_P2_SRC = r"""
    constexpr uint D = 256u;
    const uint q_h = threadgroup_position_in_grid.y;
    const uint q_idx = threadgroup_position_in_grid.z;
    const uint lane = thread_index_in_simdgroup;
    const uint l_q = uint(params[0]);
    const uint h_q = uint(params[1]);
    const size_t base = (size_t(q_h) * size_t(l_q) + size_t(q_idx)) * size_t(SPLITS);

    float g_max = -INFINITY;
    for (int sp = 0; sp < SPLITS; ++sp) {
        if (part_l[base + size_t(sp)] > 0.0f) {
            g_max = metal::max(g_max, part_m[base + size_t(sp)]);
        }
    }

    float g_l = 0.0f;
    float go[8];
    QSA_PRAGMA_UNROLL
    for (uint c = 0u; c < 8u; ++c) go[c] = 0.0f;

    for (int sp = 0; sp < SPLITS; ++sp) {
        const float lv = part_l[base + size_t(sp)];
        if (lv <= 0.0f) continue;
        const float w = metal::fast::exp2(part_m[base + size_t(sp)] - g_max);
        g_l += w * lv;
        const device float* po = part_o + (base + size_t(sp)) * size_t(D);
        QSA_PRAGMA_UNROLL
        for (uint c = 0u; c < 8u; ++c) {
            go[c] = metal::fma(w, po[c * 32u + lane], go[c]);
        }
    }

    const float inv_l = (g_l > 0.0f) ? (1.0f / g_l) : 0.0f;
    if (HAS_GATE == 1) {
        const size_t out_base = (size_t(q_idx) * size_t(h_q) + size_t(q_h)) * size_t(D);
        device T* op = out + out_base;
        QSA_PRAGMA_UNROLL
        for (uint c = 0u; c < 8u; ++c) {
            const uint d = c * 32u + lane;
            const float val = go[c] * inv_l;
            op[d] = static_cast<T>(val * qsa_sigmoid_f32(float(gate[out_base + d])));
        }
    } else {
        device T* op = out + (size_t(q_h) * size_t(l_q) + size_t(q_idx)) * size_t(D);
        QSA_PRAGMA_UNROLL
        for (uint c = 0u; c < 8u; ++c) {
            const uint d = c * 32u + lane;
            op[d] = static_cast<T>(go[c] * inv_l);
        }
    }
"""


def _make_dense_gqa8_p1_source(is_16bit: bool, has_tree: bool = False) -> str:
    if is_16bit:
        # 4.0 KB TG SRAM for COMPRESS=4, D=256 (ks_u4: 2048 B + vs_u4: 2048 B).
        tg_decl = (
            "    threadgroup uint4 ks_u4[COMPRESS * 32];\n"
            "    threadgroup uint4 vs_u4[COMPRESS * 32];\n"
            "    threadgroup T* ks = reinterpret_cast<threadgroup T*>(ks_u4);\n"
            "    threadgroup T* vs = reinterpret_cast<threadgroup T*>(vs_u4);"
        )
        stage_blk = (
            "        if (COMPRESS == 4) {\n"
            "            if (tid < 128u) {\n"
            "                ks_u4[tid] = qsa_load_u4_16bit<T>(kh + size_t(base_pos) * 256u + size_t(tid) * 8u);\n"
            "            } else {\n"
            "                const uint u = tid - 128u;\n"
            "                vs_u4[u] = qsa_load_u4_16bit<T>(vh + size_t(base_pos) * 256u + size_t(u) * 8u);\n"
            "            }\n"
            "        } else {\n"
            "            constexpr uint U4_PER_BLK = uint(COMPRESS) * 32u;\n"
            "            for (uint u = tid; u < U4_PER_BLK; u += 256u) {\n"
            "                ks_u4[u] = qsa_load_u4_16bit<T>(kh + size_t(base_pos) * 256u + size_t(u) * 8u);\n"
            "                vs_u4[u] = qsa_load_u4_16bit<T>(vh + size_t(base_pos) * 256u + size_t(u) * 8u);\n"
            "            }\n"
            "        }"
        )
        stage_tail = (
            "            const uint tail_u4 = uint(tail_len) * 32u;\n"
            "            if (COMPRESS == 4) {\n"
            "                if (tid < tail_u4) {\n"
            "                    ks_u4[tid] = qsa_load_u4_16bit<T>(kh + size_t(tail_start) * 256u + size_t(tid) * 8u);\n"
            "                } else if (tid >= 128u && (tid - 128u) < tail_u4) {\n"
            "                    const uint u = tid - 128u;\n"
            "                    vs_u4[u] = qsa_load_u4_16bit<T>(vh + size_t(tail_start) * 256u + size_t(u) * 8u);\n"
            "                }\n"
            "            } else {\n"
            "                for (uint u = tid; u < tail_u4; u += 256u) {\n"
            "                    ks_u4[u] = qsa_load_u4_16bit<T>(kh + size_t(tail_start) * 256u + size_t(u) * 8u);\n"
            "                    vs_u4[u] = qsa_load_u4_16bit<T>(vh + size_t(tail_start) * 256u + size_t(u) * 8u);\n"
            "                }\n"
            "            }"
        )
    else:
        # 8.0 KB TG SRAM for COMPRESS=4, D=256 FP32.
        tg_decl = (
            "    threadgroup float ks[COMPRESS * 256];\n"
            "    threadgroup float vs[COMPRESS * 256];"
        )
        stage_blk = (
            "        constexpr uint F4_PER_BLK = uint(COMPRESS) * 64u;\n"
            "        for (uint u = tid; u < F4_PER_BLK; u += 256u) {\n"
            "            float kf[4], vf[4];\n"
            "            qsa_load4_f32<float>(kh + size_t(base_pos) * 256u + size_t(u) * 4u, kf);\n"
            "            qsa_load4_f32<float>(vh + size_t(base_pos) * 256u + size_t(u) * 4u, vf);\n"
            "            QSA_PRAGMA_UNROLL\n"
            "            for (int j = 0; j < 4; ++j) {\n"
            "                ks[u * 4u + uint(j)] = kf[j];\n"
            "                vs[u * 4u + uint(j)] = vf[j];\n"
            "            }\n"
            "        }"
        )
        stage_tail = (
            "            const uint tail_f4 = uint(tail_len) * 64u;\n"
            "            for (uint u = tid; u < tail_f4; u += 256u) {\n"
            "                float kf[4], vf[4];\n"
            "                qsa_load4_f32<float>(kh + size_t(tail_start) * 256u + size_t(u) * 4u, kf);\n"
            "                qsa_load4_f32<float>(vh + size_t(tail_start) * 256u + size_t(u) * 4u, vf);\n"
            "                QSA_PRAGMA_UNROLL\n"
            "                for (int j = 0; j < 4; ++j) {\n"
            "                    ks[u * 4u + uint(j)] = kf[j];\n"
            "                    vs[u * 4u + uint(j)] = vf[j];\n"
            "                }\n"
            "            }"
        )

    if has_tree:
        tree_decl = "    const uint q_tmask = tree_mask[q_idx];"
        complete_blks_stmt = (
            "    const int complete_blks = (HAS_SPARSE == 1) ? (past_len / COMPRESS) : (q_end / COMPRESS);"
        )
        blk4_tree_vis = (
            "            const int tp0 = base_pos + t + 0;\n"
            "            const int tp1 = base_pos + t + 1;\n"
            "            const int tp2 = base_pos + t + 2;\n"
            "            const int tp3 = base_pos + t + 3;\n"
            "            const bool v0 = (tp0 < past_len) || ((uint(tp0 - past_len) < 32u) && (((q_tmask >> uint(tp0 - past_len)) & 1u) != 0u));\n"
            "            const bool v1 = (tp1 < past_len) || ((uint(tp1 - past_len) < 32u) && (((q_tmask >> uint(tp1 - past_len)) & 1u) != 0u));\n"
            "            const bool v2 = (tp2 < past_len) || ((uint(tp2 - past_len) < 32u) && (((q_tmask >> uint(tp2 - past_len)) & 1u) != 0u));\n"
            "            const bool v3 = (tp3 < past_len) || ((uint(tp3 - past_len) < 32u) && (((q_tmask >> uint(tp3 - past_len)) & 1u) != 0u));\n"
            "            if (!(v0 || v1 || v2 || v3)) continue;"
        )
        blk4_softmax = (
            "            d0 = v0 ? (metal::simd_sum(d0) * scale_log2) : -INFINITY;\n"
            "            d1 = v1 ? (metal::simd_sum(d1) * scale_log2) : -INFINITY;\n"
            "            d2 = v2 ? (metal::simd_sum(d2) * scale_log2) : -INFINITY;\n"
            "            d3 = v3 ? (metal::simd_sum(d3) * scale_log2) : -INFINITY;\n"
            "            const float m4 = metal::max(metal::max(d0, d1), metal::max(d2, d3));\n"
            "            const float new_m = metal::max(m, m4);\n"
            "            const float alpha = (l == 0.0f) ? 0.0f : metal::fast::exp2(m - new_m);\n"
            "            const float p0 = v0 ? metal::fast::exp2(d0 - new_m) : 0.0f;\n"
            "            const float p1 = v1 ? metal::fast::exp2(d1 - new_m) : 0.0f;\n"
            "            const float p2 = v2 ? metal::fast::exp2(d2 - new_m) : 0.0f;\n"
            "            const float p3 = v3 ? metal::fast::exp2(d3 - new_m) : 0.0f;\n"
            "            l = l * alpha + (p0 + p1 + p2 + p3);\n"
            "            m = new_m;"
        )
        blk1_tree_skip = (
            "            const int tpos_b1 = base_pos + t;\n"
            "            if (tpos_b1 >= past_len && ((uint(tpos_b1 - past_len) >= 32u) || (((q_tmask >> uint(tpos_b1 - past_len)) & 1u) == 0u))) continue;"
        )
        tail_block = (
            "    if (int(sp) == SPLITS - 1) {\n"
            "        const int tail_start_all = complete_blks * COMPRESS;\n"
            "        const int tail_len_all = q_end - tail_start_all;\n"
            "        for (int t_off = 0; t_off < tail_len_all; t_off += COMPRESS) {\n"
            "            const int tail_start = tail_start_all + t_off;\n"
            "            const int tail_len = metal::min(COMPRESS, tail_len_all - t_off);\n"
            + stage_tail
            + "\n            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "            for (int t = 0; t < tail_len; ++t) {\n"
            "                const int tpos = tail_start + t;\n"
            "                if (tpos >= past_len && ((uint(tpos - past_len) >= 32u) || (((q_tmask >> uint(tpos - past_len)) & 1u) == 0u))) continue;\n"
            "                float dot = 0.0f;\n"
            "                QSA_PRAGMA_UNROLL\n"
            "                for (uint c = 0u; c < 8u; ++c) {\n"
            "                    dot = metal::fma(qv[c], float(ks[size_t(t) * 256u + c * 32u + lane]), dot);\n"
            "                }\n"
            "                dot = metal::simd_sum(dot) * scale_log2;\n"
            "                const float new_m = metal::max(m, dot);\n"
            "                const float alpha = (l == 0.0f) ? 0.0f : metal::fast::exp2(m - new_m);\n"
            "                const float pv = metal::fast::exp2(dot - new_m);\n"
            "                l = l * alpha + pv;\n"
            "                m = new_m;\n"
            "                QSA_PRAGMA_UNROLL\n"
            "                for (uint c = 0u; c < 8u; ++c) {\n"
            "                    acc[c] = metal::fma(acc[c], alpha, pv * float(vs[size_t(t) * 256u + c * 32u + lane]));\n"
            "                }\n"
            "            }\n"
            "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "        }\n"
            "    }"
        )
    else:
        tree_decl = ""
        complete_blks_stmt = "    const int complete_blks = q_end / COMPRESS;"
        blk4_tree_vis = ""
        blk4_softmax = (
            "            d0 = metal::simd_sum(d0) * scale_log2;\n"
            "            d1 = metal::simd_sum(d1) * scale_log2;\n"
            "            d2 = metal::simd_sum(d2) * scale_log2;\n"
            "            d3 = metal::simd_sum(d3) * scale_log2;\n"
            "            const float m4 = metal::max(metal::max(d0, d1), metal::max(d2, d3));\n"
            "            const float new_m = metal::max(m, m4);\n"
            "            const float alpha = (l == 0.0f) ? 0.0f : metal::fast::exp2(m - new_m);\n"
            "            const float p0 = metal::fast::exp2(d0 - new_m);\n"
            "            const float p1 = metal::fast::exp2(d1 - new_m);\n"
            "            const float p2 = metal::fast::exp2(d2 - new_m);\n"
            "            const float p3 = metal::fast::exp2(d3 - new_m);\n"
            "            l = l * alpha + (p0 + p1 + p2 + p3);\n"
            "            m = new_m;"
        )
        blk1_tree_skip = ""
        tail_block = (
            "    if (int(sp) == SPLITS - 1) {\n"
            "        const int tail_start = complete_blks * COMPRESS;\n"
            "        const int tail_len = q_end - tail_start;\n"
            "        if (tail_len > 0) {\n"
            + stage_tail
            + "\n            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "            for (int t = 0; t < tail_len; ++t) {\n"
            "                float dot = 0.0f;\n"
            "                QSA_PRAGMA_UNROLL\n"
            "                for (uint c = 0u; c < 8u; ++c) {\n"
            "                    dot = metal::fma(qv[c], float(ks[size_t(t) * 256u + c * 32u + lane]), dot);\n"
            "                }\n"
            "                dot = metal::simd_sum(dot) * scale_log2;\n"
            "                const float new_m = metal::max(m, dot);\n"
            "                const float alpha = (l == 0.0f) ? 0.0f : metal::fast::exp2(m - new_m);\n"
            "                const float pv = metal::fast::exp2(dot - new_m);\n"
            "                l = l * alpha + pv;\n"
            "                m = new_m;\n"
            "                QSA_PRAGMA_UNROLL\n"
            "                for (uint c = 0u; c < 8u; ++c) {\n"
            "                    acc[c] = metal::fma(acc[c], alpha, pv * float(vs[size_t(t) * 256u + c * 32u + lane]));\n"
            "                }\n"
            "            }\n"
            "        }\n"
            "    }"
        )

    return (
        _DENSE_GQA8_P1_TEMPLATE.replace("__TG_DECL__", tg_decl)
        .replace("__STAGE_BLK__", stage_blk)
        .replace("__TREE_DECL__", tree_decl)
        .replace("__COMPLETE_BLKS__", complete_blks_stmt)
        .replace("__BLK4_TREE_VIS__", blk4_tree_vis)
        .replace("__BLK4_SOFTMAX__", blk4_softmax)
        .replace("__BLK1_TREE_SKIP__", blk1_tree_skip)
        .replace("__TAIL_BLOCK__", tail_block)
    )


@functools.lru_cache(maxsize=None)
def _get_dense_gqa8_p1_kernel(is_16bit: bool, has_tree: bool = False):
    tag = "16b" if is_16bit else "f32"
    in_names = ["q", "k", "v", "top_blocks", "gate", "params", "scale_arr"]
    if has_tree:
        in_names.append("tree_mask")
    return mx.fast.metal_kernel(
        name=f"coastline_qwen4_qsa_dense_gqa8_p1_{tag}" + ("_tree" if has_tree else ""),
        input_names=in_names,
        output_names=["out_direct", "part_o", "part_m", "part_l"],
        source=_make_dense_gqa8_p1_source(is_16bit, has_tree=has_tree),
        header=_QSA_IO_HEADER,
        ensure_row_contiguous=True,
    )


@functools.lru_cache(maxsize=None)
def _get_dense_gqa8_p2_kernel():
    return mx.fast.metal_kernel(
        name="coastline_qwen4_qsa_dense_gqa8_p2",
        input_names=["part_o", "part_m", "part_l", "gate", "params"],
        output_names=["out"],
        source=_DENSE_GQA8_P2_SRC,
        header=_QSA_IO_HEADER,
        ensure_row_contiguous=True,
    )


def qwen4_qsa_dense_gqa8_attention(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    past_len: int,
    scale: float,
    top_blocks: Optional[mx.array] = None,
    compress_ratio: int = 4,
    gate: Optional[mx.array] = None,
    *,
    splits: Optional[int] = None,
    tree_mask: Optional[Union[mx.array, Sequence[int]]] = None,
) -> mx.array:
    """Shared-KV GQA=8 BF16/FP16/FP32 attention (`4.0 KB` TG SRAM, 4-tok block softmax, fused gate & optional tree mask).

    Ports `oxil_q4_qsa_attn_dense_gqa8_p1` + Pass 2 split-merge kernel:
      - `TG = 256` (8 SGs = 1 SG per Q head in the GQA=8 group), `Grid = (256, h_kv, L_q * splits)`
        (i.e. `(256, 2, L_q * splits)` for Qwen4 `16Q/2KV`).
      - 8 query heads share 1 cooperative KV block load into `4.0 KB` TG SRAM (`ks[4*256]` + `vs[4*256]`).
      - Unified `HAS_SPARSE=0` (`top_blocks is None`, causal dense) AND `HAS_SPARSE=1`
        (`top_blocks` selected complete blocks + exact causal incomplete tail).
      - Optional `[L_q]` 16-bit ancestor bitmask `tree_mask` for `tpos >= past_len`
        (`((tree_mask[q_idx] >> (tpos - past_len)) & 1u) != 0u`, zero overhead when `None`).
      - 4-token block online-softmax (`d0..d3` -> 1 `fast::exp2` alpha & 1 rescale per 4 tokens).
      - Optional fused `output * sigmoid(gate)` epilogue (`HAS_GATE=1`) writing contiguous
        `(1, L_q, h_q * 256)` directly (instead of `(1, h_q, L_q, 256)`).
    """
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4 or int(q.shape[0]) != 1:
        raise ValueError(
            f"qwen4_qsa_dense_gqa8_attention expects B=1 4D tensors, got q={q.shape}, k={k.shape}, v={v.shape}"
        )
    h_q = int(q.shape[1])
    l_q = int(q.shape[2])
    d = int(q.shape[3])
    h_kv = int(k.shape[1])
    k_cap = int(k.shape[2])
    if d != 256 or h_kv <= 0 or h_q != h_kv * 8:
        raise ValueError(
            f"qwen4_qsa_dense_gqa8_attention requires GQA=8 & D=256, got q={q.shape}, k={k.shape}"
        )
    if tuple(int(s) for s in v.shape) != tuple(int(s) for s in k.shape) or int(k.shape[0]) != 1 or int(k.shape[3]) != 256:
        raise ValueError(f"Mismatched k/v shapes: k={k.shape}, v={v.shape}")

    comp = int(compress_ratio)
    past = int(past_len)
    if comp < 1 or past < 0 or past + l_q > k_cap:
        raise ValueError(f"Invalid past_len={past}, L_q={l_q}, kL={k_cap}, compress_ratio={comp}")

    has_gate = gate is not None
    if gate is not None:
        if gate.ndim == 4 and tuple(int(s) for s in gate.shape) == (1, l_q, h_q, d):
            gate_arg = mx.contiguous(gate.reshape(1, l_q, h_q * d))
        elif gate.ndim == 3 and tuple(int(s) for s in gate.shape) == (1, l_q, h_q * d):
            gate_arg = mx.contiguous(gate)
        else:
            raise ValueError(
                f"gate must have shape (1, {l_q}, {h_q * d}) or (1, {l_q}, {h_q}, {d}), got {gate.shape}"
            )
    else:
        gate_arg = _get_dummy_gate(q.dtype)

    out_shape = (1, l_q, h_q * d) if has_gate else (1, h_q, l_q, d)
    if l_q == 0:
        return mx.zeros(out_shape, dtype=q.dtype)

    has_tree = tree_mask is not None
    tm_arg = _normalize_tree_mask(tree_mask, l_q) if tree_mask is not None else None

    if top_blocks is not None:
        tb_arg, k_sel = _normalize_top_blocks(top_blocks, l_q)
        has_sparse = True
        n_iter_est = k_sel
    else:
        tb_arg = _get_dummy_i32()
        k_sel = 1
        has_sparse = False
        n_iter_est = (past + l_q) // comp

    if (
        not qwen4_qsa_gqa8_attn_enabled()
        or q.dtype not in (mx.bfloat16, mx.float16, mx.float32)
        or k.dtype != q.dtype
        or v.dtype != q.dtype
    ):
        if has_sparse:
            assert top_blocks is not None
            out = _reference_sparse_qsa_sdpa(
                q, k, v, top_blocks, past, scale, comp, tree_mask_u32=tm_arg
            )
        else:
            k_use = k[:, :, : past + l_q, :] if past + l_q < k_cap else k
            v_use = v[:, :, : past + l_q, :] if past + l_q < k_cap else v
            if tm_arg is not None:
                eff_mask: Any = _build_tree_visibility_mask(tm_arg, past, l_q, past + l_q)[None, None, :, :]
            else:
                eff_mask = "causal" if l_q > 1 else None
            out = mx.fast.scaled_dot_product_attention(
                q, k_use, v_use, scale=scale, mask=eff_mask
            )
        if has_gate:
            flat = out.transpose(0, 2, 1, 3).reshape(1, l_q, h_q * d)
            return (flat.astype(mx.float32) * mx.sigmoid(gate_arg.astype(mx.float32))).astype(q.dtype)
        return out

    if splits is not None:
        eff_splits = int(splits)
        if eff_splits < 1:
            raise ValueError(f"splits must be >= 1, got {splits}")
    elif l_q == 1:
        if n_iter_est < 32:
            eff_splits = 1
        elif n_iter_est < 64:
            eff_splits = 4
        elif n_iter_est < 128:
            eff_splits = 8
        else:
            eff_splits = 16
    elif l_q <= 8:
        if n_iter_est < 64:
            eff_splits = 1
        elif n_iter_est < 256:
            eff_splits = 4
        else:
            eff_splits = 8
    else:
        eff_splits = 1

    direct_shape = out_shape if eff_splits == 1 else (1,)
    po_shape = (h_q, l_q, eff_splits, d) if eff_splits > 1 else (1,)
    pm_shape = (h_q, l_q, eff_splits) if eff_splits > 1 else (1,)

    is_16bit = q.dtype in (mx.bfloat16, mx.float16)
    p1_kernel = _get_dense_gqa8_p1_kernel(is_16bit, has_tree=has_tree)
    p1_inputs = [
        q,
        k,
        v,
        tb_arg,
        gate_arg,
        _get_i32_params(l_q, k_cap, k_sel, past),
        _get_f32_buf(scale),
    ]
    if tm_arg is not None:
        p1_inputs.append(tm_arg)
    p1 = p1_kernel(
        inputs=p1_inputs,
        template=[
            ("T", q.dtype),
            ("TG", gate_arg.dtype),
            ("SPLITS", eff_splits),
            ("COMPRESS", comp),
            ("HAS_SPARSE", 1 if has_sparse else 0),
            ("HAS_GATE", 1 if has_gate else 0),
        ],
        output_shapes=[direct_shape, po_shape, pm_shape, pm_shape],
        output_dtypes=[q.dtype, mx.float32, mx.float32, mx.float32],
        grid=(256, h_kv, l_q * eff_splits),
        threadgroup=(256, 1, 1),
    )
    if eff_splits == 1:
        return p1[0]

    p2_kernel = _get_dense_gqa8_p2_kernel()
    return p2_kernel(
        inputs=[p1[1], p1[2], p1[3], gate_arg, _get_i32_params(l_q, h_q)],
        template=[
            ("T", q.dtype),
            ("TG", gate_arg.dtype),
            ("SPLITS", eff_splits),
            ("HAS_GATE", 1 if has_gate else 0),
        ],
        output_shapes=[out_shape],
        output_dtypes=[q.dtype],
        grid=(32, h_q, l_q),
        threadgroup=(32, 1, 1),
    )[0]


def qwen4_qsa_compact_kv_rows(
    keys: mx.array,
    values: mx.array,
    past_len: int,
    commit_indices: Sequence[int],
) -> Tuple[mx.array, mx.array]:
    """Compact `[B, H_kv, cap, D]` KV rows along strictly-ascending `commit_indices` after tree verify.

    Moves `[..., past_len + idx[i], :]` -> `[..., past_len + i, :]` for each `i`, returning
    updated `(keys, values)`. Fast zero-op return when `commit_indices == list(range(len(commit_indices)))`.
    """
    if keys.ndim != 4 or values.ndim != 4 or tuple(int(s) for s in keys.shape) != tuple(int(s) for s in values.shape):
        raise ValueError(
            f"qwen4_qsa_compact_kv_rows expects matching 4D (B, H_kv, cap, D) tensors, "
            f"got keys={keys.shape}, values={values.shape}"
        )
    past = int(past_len)
    cap = int(keys.shape[2])
    if past < 0 or past > cap:
        raise ValueError(f"Invalid past_len={past} for KV capacity cap={cap}")

    indices = [int(idx) for idx in commit_indices]
    keep = len(indices)
    if keep == 0:
        return keys, values
    for i, idx in enumerate(indices):
        if idx < 0 or past + idx >= cap:
            raise ValueError(
                f"commit_indices[{i}]={idx} out of range for past_len={past}, cap={cap}"
            )
        if i > 0 and idx <= indices[i - 1]:
            raise ValueError(f"commit_indices must be strictly ascending, got {indices}")

    first_diff = next((i for i, idx in enumerate(indices) if idx != i), keep)
    if first_diff == keep:
        return keys, values

    src_pos = mx.array([past + idx for idx in indices[first_diff:]], dtype=mx.int32)
    dst_start = past + first_diff
    dst_end = past + keep
    keys[..., dst_start:dst_end, :] = mx.take(keys, src_pos, axis=2)
    values[..., dst_start:dst_end, :] = mx.take(values, src_pos, axis=2)
    return keys, values
