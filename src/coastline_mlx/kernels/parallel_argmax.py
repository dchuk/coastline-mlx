"""2-Pass Multi-Threadgroup Vectorized Parallel ArgMax, Top-2 & Top-K Metal Kernels.

MLX's built-in `mx.argmax` over a single 248,320-element vocabulary row dispatches
only 1 threadgroup (leaving 13/14 GPU cores idle on Apple M1 Pro). This module:

  1. Splits each row into `parts = ceil(scan_v / chunk)` threadgroups (`chunk = 8192`
     by default; adaptive `chunk = 1024` for single-row `16384 <= scan_v <= 65536`
     shortlists to expose 16-64 TGs instead of 6) in Pass 1 and reduces the tiny
     `[R, parts]` partials in 1 SIMD-group/row in Pass 2.
  2. Uses vectorized 16-byte loads (`uint4` for 8x bf16/fp16, `float4` for 4x fp32)
     whenever `(reinterpret_cast<ulong>(row_ptr) & 15ul) == 0ul`, with exact scalar
     fallback for unaligned rows/slices and tail elements.
  3. Supports zero-copy `valid_vocab` masking (`0 ..< valid_vocab` while preserving
     full row stride `V`) so Qwen4 masks reserved tokens `248077..248319` with zero
     allocation (`qwen4_valid_vocab`).
  4. Provides single-pass `parallel_argmax_top2` returning `(top1_idx, top1_val, top2_val)`
     in ONE DRAM read for logit-margin feedback in speculative decoding.

Guarantees 100% bit-exact parity with `mx.argmax(logits[..., :valid_vocab], axis=-1)`
across `float32`, `bfloat16`, and `float16`, including lowest-index tie-breaking,
all-`-inf` rows, signed zeros, and lowest-index NaN semantics.

Controlled dynamically by:
  - `COASTLINE_PARALLEL_ARGMAX` (default `"1"`)
  - `COASTLINE_PARALLEL_ARGMAX_VECTOR` (default `"1"`)
  - `COASTLINE_QWEN4_MASK_RESERVED` (default `"1"`)
"""

from __future__ import annotations

import functools
import math
import os
from typing import Optional, Tuple, Union

import mlx.core as mx
import numpy as np

_ELEMS_PER_TG: int = 8192
_SHORTLIST_ELEMS_PER_TG: int = 1024
_TPB: int = 256
_TOPK_ELEMS_PER_TG: int = 4096
_TOPK_MAX_K: int = 32
_MAX_GRID_ROWS: int = 65535
_TAIL_PRUNE_SPLITS: int = 8
_TAIL_PRUNE_DEFAULT_MAX_CANDS: int = 4096

QWEN4_VOCAB_SIZE: int = 248320
QWEN4_VALID_VOCAB: int = 248077

_ARGMAX_HEADER = r"""
#include <metal_stdlib>
#include <metal_simdgroup>
using namespace metal;

struct coastline_f32x8 {
    float v[8];
};

template <typename T>
inline bool coastline_ptr_aligned16(const device T* ptr) {
    return (reinterpret_cast<ulong>(ptr) & 15ul) == 0ul;
}

template <typename T>
inline bool coastline_ptr_aligned16(const constant T* ptr) {
    return false;
}

template <typename T>
inline coastline_f32x8 coastline_load_vec8_16b(const device T* ptr) {
    const uint4 w = *(reinterpret_cast<const device uint4*>(ptr));
    const ushort2 h0 = as_type<ushort2>(w.x);
    const ushort2 h1 = as_type<ushort2>(w.y);
    const ushort2 h2 = as_type<ushort2>(w.z);
    const ushort2 h3 = as_type<ushort2>(w.w);
    coastline_f32x8 out;
    out.v[0] = static_cast<float>(as_type<T>(h0.x));
    out.v[1] = static_cast<float>(as_type<T>(h0.y));
    out.v[2] = static_cast<float>(as_type<T>(h1.x));
    out.v[3] = static_cast<float>(as_type<T>(h1.y));
    out.v[4] = static_cast<float>(as_type<T>(h2.x));
    out.v[5] = static_cast<float>(as_type<T>(h2.y));
    out.v[6] = static_cast<float>(as_type<T>(h3.x));
    out.v[7] = static_cast<float>(as_type<T>(h3.y));
    return out;
}

template <typename T>
inline coastline_f32x8 coastline_load_vec8_16b(const constant T* ptr) {
    coastline_f32x8 out;
    for (uint k = 0u; k < 8u; ++k) {
        out.v[k] = static_cast<float>(ptr[k]);
    }
    return out;
}

inline float4 coastline_load_vec4_f32(const device float* ptr) {
    return *(reinterpret_cast<const device float4*>(ptr));
}

inline float4 coastline_load_vec4_f32(const constant float* ptr) {
    return float4(ptr[0], ptr[1], ptr[2], ptr[3]);
}

inline bool coastline_is_nan_f32(float x) {
    return (as_type<uint>(x) & 0x7FFFFFFFu) > 0x7F800000u;
}

inline bool coastline_argmax_better(
    float cur_val,
    uint cur_idx,
    float best_val,
    uint best_idx
) {
    if (cur_idx == 0xFFFFFFFFu) {
        return false;
    }
    if (best_idx == 0xFFFFFFFFu) {
        return true;
    }
    bool cur_nan = coastline_is_nan_f32(cur_val);
    bool best_nan = coastline_is_nan_f32(best_val);
    if (cur_nan) {
        return (!best_nan) || (cur_idx < best_idx);
    }
    if (best_nan) {
        return false;
    }
    return (cur_val > best_val) || ((cur_val == best_val) && (cur_idx < best_idx));
}

inline void coastline_top2_insert(
    thread float& v1,
    thread uint& i1,
    thread float& v2,
    thread uint& i2,
    float v,
    uint idx
) {
    if (idx == 0xFFFFFFFFu || idx == i1 || idx == i2) {
        return;
    }
    if (coastline_argmax_better(v, idx, v1, i1)) {
        v2 = v1;
        i2 = i1;
        v1 = v;
        i1 = idx;
    } else if (coastline_argmax_better(v, idx, v2, i2)) {
        v2 = v;
        i2 = idx;
    }
}

// Strict total order for top-K: finite/inf values descending, lowest index wins ties,
// NaNs placed at the bottom (matching `np.argsort(-x, kind="stable")`), sentinel 0xFFFFFFFFu last.
inline bool coastline_topk_better(
    float cur_val,
    uint cur_idx,
    float best_val,
    uint best_idx
) {
    if (cur_idx == 0xFFFFFFFFu) {
        return false;
    }
    if (best_idx == 0xFFFFFFFFu) {
        return true;
    }
    bool cur_nan = coastline_is_nan_f32(cur_val);
    bool best_nan = coastline_is_nan_f32(best_val);
    if (cur_nan) {
        return best_nan && (cur_idx < best_idx);
    }
    if (best_nan) {
        return true;
    }
    return (cur_val > best_val) || ((cur_val == best_val) && (cur_idx < best_idx));
}

inline void coastline_bitonic_cmp_swap(
    thread float& val,
    thread uint& idx,
    uint lane,
    ushort step,
    bool dir_asc
) {
    float ov = metal::simd_shuffle_xor(val, step);
    uint oi = metal::simd_shuffle_xor(idx, step);
    bool is_hi = ((lane & uint(step)) != 0u);
    bool keep_better = (is_hi == dir_asc);
    if (keep_better) {
        if (coastline_topk_better(ov, oi, val, idx)) {
            val = ov;
            idx = oi;
        }
    } else {
        if (coastline_topk_better(val, idx, ov, oi)) {
            val = ov;
            idx = oi;
        }
    }
}

// 5-step bitonic merge of a 32-lane bitonic sequence into descending order (lane 0 = best).
inline void coastline_bitonic_merge_desc_32(thread float& val, thread uint& idx, uint lane) {
    coastline_bitonic_cmp_swap(val, idx, lane, 16u, false);
    coastline_bitonic_cmp_swap(val, idx, lane,  8u, false);
    coastline_bitonic_cmp_swap(val, idx, lane,  4u, false);
    coastline_bitonic_cmp_swap(val, idx, lane,  2u, false);
    coastline_bitonic_cmp_swap(val, idx, lane,  1u, false);
}

// 15-step full warp bitonic sort of 32 lanes into ascending order (lane 0 = worst, lane 31 = best).
inline void coastline_bitonic_sort_asc_32(thread float& val, thread uint& idx, uint lane) {
    bool d2 = ((lane & 2u) == 0u);
    coastline_bitonic_cmp_swap(val, idx, lane, 1u, d2);

    bool d4 = ((lane & 4u) == 0u);
    coastline_bitonic_cmp_swap(val, idx, lane, 2u, d4);
    coastline_bitonic_cmp_swap(val, idx, lane, 1u, d4);

    bool d8 = ((lane & 8u) == 0u);
    coastline_bitonic_cmp_swap(val, idx, lane, 4u, d8);
    coastline_bitonic_cmp_swap(val, idx, lane, 2u, d8);
    coastline_bitonic_cmp_swap(val, idx, lane, 1u, d8);

    bool d16 = ((lane & 16u) == 0u);
    coastline_bitonic_cmp_swap(val, idx, lane, 8u, d16);
    coastline_bitonic_cmp_swap(val, idx, lane, 4u, d16);
    coastline_bitonic_cmp_swap(val, idx, lane, 2u, d16);
    coastline_bitonic_cmp_swap(val, idx, lane, 1u, d16);

    // Final stage (size=32): all lanes 0..31 merge ascending.
    coastline_bitonic_cmp_swap(val, idx, lane, 16u, true);
    coastline_bitonic_cmp_swap(val, idx, lane,  8u, true);
    coastline_bitonic_cmp_swap(val, idx, lane,  4u, true);
    coastline_bitonic_cmp_swap(val, idx, lane,  2u, true);
    coastline_bitonic_cmp_swap(val, idx, lane,  1u, true);
}
"""


def parallel_argmax_enabled() -> bool:
    """Return True unless disabled via `COASTLINE_PARALLEL_ARGMAX=0`."""
    raw = os.environ.get("COASTLINE_PARALLEL_ARGMAX", "1").strip().lower()
    return raw not in ("0", "false", "no", "off")


def parallel_argmax_vector_enabled() -> bool:
    """Return True unless 16-byte vectorized loads are disabled via `COASTLINE_PARALLEL_ARGMAX_VECTOR=0`."""
    raw = os.environ.get("COASTLINE_PARALLEL_ARGMAX_VECTOR", "1").strip().lower()
    return raw not in ("0", "false", "no", "off")


def qwen4_mask_reserved_enabled() -> bool:
    """Return True unless Qwen4 reserved-token masking is disabled via `COASTLINE_QWEN4_MASK_RESERVED=0`."""
    raw = os.environ.get("COASTLINE_QWEN4_MASK_RESERVED", "1").strip().lower()
    return raw not in ("0", "false", "no", "off")


def qwen4_valid_vocab(vocab_size: int) -> Optional[int]:
    """Return `248077` for Qwen4 (`vocab_size == 248320`) when reserved masking is enabled, else `None`."""
    if int(vocab_size) == QWEN4_VOCAB_SIZE and qwen4_mask_reserved_enabled():
        return QWEN4_VALID_VOCAB
    return None


def _resolve_argmax_chunk(rows: int, scan_v: int) -> int:
    """Choose Pass-1 elements/TG: `1024` for single-row `16384..65536` shortlists, else `8192`."""
    if rows == 1 and 16384 <= scan_v <= 65536:
        return _SHORTLIST_ELEMS_PER_TG
    return _ELEMS_PER_TG


def _resolve_valid_vocab(vocab: int, valid_vocab: Optional[int]) -> int:
    if valid_vocab is None:
        return vocab
    vv = int(valid_vocab)
    if vv <= 0 or vv > vocab:
        raise ValueError(f"valid_vocab ({vv}) must be in 1..{vocab}")
    return vv


@functools.lru_cache(maxsize=64)
def _get_bounds_u32(limit: int) -> mx.array:
    return mx.array([int(limit)], dtype=mx.uint32)


def _slice_axis_prefix(arr: mx.array, axis: int, limit: int) -> mx.array:
    if limit >= int(arr.shape[axis]):
        return arr
    sl = [slice(None)] * arr.ndim
    sl[axis] = slice(0, limit)
    return arr[tuple(sl)]


# ==============================================================================
# 1. Parallel ArgMax (Vectorized 16B Loads + Adaptive Shortlist CHUNK + Zero-Copy valid_vocab)
# ==============================================================================


@functools.lru_cache(maxsize=None)
def _get_parallel_argmax_partial_kernel(is_fp32: bool, vectorized: bool):
    """Pass 1: `parts = ceil(limit / CHUNK)` TGs/row x 256 threads with 16-byte vectorized loads."""
    if vectorized and not is_fp32:
        scan_body = r"""
        const bool aligned16 = coastline_ptr_aligned16(row_ptr);
        if (aligned16) {
            for (uint i0 = start + tid * 8u; i0 < stop; i0 += 2048u) {
                if (i0 + 8u <= stop) {
                    coastline_f32x8 blk = coastline_load_vec8_16b<T>(row_ptr + i0);
                    #pragma unroll
                    for (uint k = 0u; k < 8u; ++k) {
                        uint idx = i0 + k;
                        float v = blk.v[k];
                        if (coastline_argmax_better(v, idx, best_val, best_idx)) {
                            best_val = v;
                            best_idx = idx;
                        }
                    }
                } else {
                    for (uint i = i0; i < stop; ++i) {
                        float v = static_cast<float>(row_ptr[i]);
                        if (coastline_argmax_better(v, i, best_val, best_idx)) {
                            best_val = v;
                            best_idx = i;
                        }
                    }
                }
            }
        } else {
            for (uint i = start + tid; i < stop; i += 256u) {
                float v = static_cast<float>(row_ptr[i]);
                if (coastline_argmax_better(v, i, best_val, best_idx)) {
                    best_val = v;
                    best_idx = i;
                }
            }
        }
        """
    elif vectorized and is_fp32:
        scan_body = r"""
        const bool aligned16 = coastline_ptr_aligned16(row_ptr);
        if (aligned16) {
            for (uint i0 = start + tid * 4u; i0 < stop; i0 += 1024u) {
                if (i0 + 4u <= stop) {
                    float4 blk = coastline_load_vec4_f32(row_ptr + i0);
                    float vals[4] = {blk.x, blk.y, blk.z, blk.w};
                    #pragma unroll
                    for (uint k = 0u; k < 4u; ++k) {
                        uint idx = i0 + k;
                        float v = vals[k];
                        if (coastline_argmax_better(v, idx, best_val, best_idx)) {
                            best_val = v;
                            best_idx = idx;
                        }
                    }
                } else {
                    for (uint i = i0; i < stop; ++i) {
                        float v = static_cast<float>(row_ptr[i]);
                        if (coastline_argmax_better(v, i, best_val, best_idx)) {
                            best_val = v;
                            best_idx = i;
                        }
                    }
                }
            }
        } else {
            for (uint i = start + tid; i < stop; i += 256u) {
                float v = static_cast<float>(row_ptr[i]);
                if (coastline_argmax_better(v, i, best_val, best_idx)) {
                    best_val = v;
                    best_idx = i;
                }
            }
        }
        """
    else:
        scan_body = r"""
        for (uint i = start + tid; i < stop; i += 256u) {
            float v = static_cast<float>(row_ptr[i]);
            if (coastline_argmax_better(v, i, best_val, best_idx)) {
                best_val = v;
                best_idx = i;
            }
        }
        """

    source = f"""
        const uint tid = thread_position_in_threadgroup.x; // 0..255
        const uint lane = thread_index_in_simdgroup;       // 0..31
        const uint sg = simdgroup_index_in_threadgroup;    // 0..7
        const uint part = threadgroup_position_in_grid.x;  // 0..parts-1
        const uint row = threadgroup_position_in_grid.y;   // 0..R-1

        const uint V = uint(logits_shape[1]);
        const uint limit = uint(bounds[0]);
        const uint parts = (limit + uint(CHUNK) - 1u) / uint(CHUNK);
        const uint start = part * uint(CHUNK);
        const uint stop = min(limit, start + uint(CHUNK));
        auto row_ptr = logits + ulong(row) * ulong(V);

        float best_val = as_type<float>(0xFF800000u);
        uint best_idx = 0xFFFFFFFFu;
{scan_body}
        // Intra-SIMD-group reduction (32 lanes -> lane 0)
        #pragma unroll
        for (ushort offset = 16u; offset > 0u; offset >>= 1u) {{
            float ov = metal::simd_shuffle_down(best_val, offset);
            uint oi = metal::simd_shuffle_down(best_idx, offset);
            if (coastline_argmax_better(ov, oi, best_val, best_idx)) {{
                best_val = ov;
                best_idx = oi;
            }}
        }}

        // Cross-SIMD-group reduction (8 SGs -> lane 0 of SG 0)
        threadgroup float sg_vals[8];
        threadgroup uint sg_idxs[8];
        if (lane == 0u) {{
            sg_vals[sg] = best_val;
            sg_idxs[sg] = best_idx;
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg == 0u) {{
            float v = (lane < 8u) ? sg_vals[lane] : as_type<float>(0xFF800000u);
            uint ix = (lane < 8u) ? sg_idxs[lane] : 0xFFFFFFFFu;
            #pragma unroll
            for (ushort offset = 4u; offset > 0u; offset >>= 1u) {{
                float ov = metal::simd_shuffle_down(v, offset);
                uint oi = metal::simd_shuffle_down(ix, offset);
                if (coastline_argmax_better(ov, oi, v, ix)) {{
                    v = ov;
                    ix = oi;
                }}
            }}
            if (lane == 0u) {{
                const ulong out_off = ulong(row) * ulong(parts) + ulong(part);
                partial_vals[out_off] = v;
                partial_idx[out_off] = ix;
            }}
        }}
    """
    tag = f"{'f32' if is_fp32 else 'b16'}_{'vec' if vectorized else 'scl'}"
    return mx.fast.metal_kernel(
        name=f"coastline_parallel_argmax_partial_{tag}",
        input_names=["logits", "bounds"],
        output_names=["partial_vals", "partial_idx"],
        source=source,
        header=_ARGMAX_HEADER,
        ensure_row_contiguous=True,
    )


@functools.lru_cache(maxsize=1)
def _get_parallel_argmax_final_kernel():
    """Pass 2: 1 SIMD-group/row (`TPB=32`) over `[R, parts]` -> `[R]` `uint32`."""
    source = r"""
        const uint lane = thread_index_in_simdgroup;      // 0..31
        const uint row = threadgroup_position_in_grid.y;  // 0..R-1
        const uint parts = uint(partial_vals_shape[1]);

        auto row_vals = partial_vals + ulong(row) * ulong(parts);
        auto row_idxs = partial_idx + ulong(row) * ulong(parts);

        float best_val = as_type<float>(0xFF800000u);
        uint best_idx = 0xFFFFFFFFu;

        for (uint p = lane; p < parts; p += 32u) {
            float v = row_vals[p];
            uint ix = row_idxs[p];
            if (coastline_argmax_better(v, ix, best_val, best_idx)) {
                best_val = v;
                best_idx = ix;
            }
        }

        #pragma unroll
        for (ushort offset = 16u; offset > 0u; offset >>= 1u) {
            float ov = metal::simd_shuffle_down(best_val, offset);
            uint oi = metal::simd_shuffle_down(best_idx, offset);
            if (coastline_argmax_better(ov, oi, best_val, best_idx)) {
                best_val = ov;
                best_idx = oi;
            }
        }

        if (lane == 0u) {
            out_idx[row] = best_idx;
        }
    """
    return mx.fast.metal_kernel(
        name="coastline_parallel_argmax_final",
        input_names=["partial_vals", "partial_idx"],
        output_names=["out_idx"],
        source=source,
        header=_ARGMAX_HEADER,
        ensure_row_contiguous=True,
    )


# ==============================================================================
# 2. Single-Pass Parallel ArgMax + Top-2 (Logit Margin Feedback in 1 DRAM Read)
# ==============================================================================


@functools.lru_cache(maxsize=None)
def _get_parallel_argmax_top2_partial_kernel(is_fp32: bool, vectorized: bool):
    """Pass 1 of single-DRAM-read top-2 argmax: tracks `(v1, i1, v2, i2)` per thread/TG/row."""
    if vectorized and not is_fp32:
        scan_body = r"""
        const bool aligned16 = coastline_ptr_aligned16(row_ptr);
        if (aligned16) {
            for (uint i0 = start + tid * 8u; i0 < stop; i0 += 2048u) {
                if (i0 + 8u <= stop) {
                    coastline_f32x8 blk = coastline_load_vec8_16b<T>(row_ptr + i0);
                    #pragma unroll
                    for (uint k = 0u; k < 8u; ++k) {
                        coastline_top2_insert(v1, i1, v2, i2, blk.v[k], i0 + k);
                    }
                } else {
                    for (uint i = i0; i < stop; ++i) {
                        coastline_top2_insert(v1, i1, v2, i2, static_cast<float>(row_ptr[i]), i);
                    }
                }
            }
        } else {
            for (uint i = start + tid; i < stop; i += 256u) {
                coastline_top2_insert(v1, i1, v2, i2, static_cast<float>(row_ptr[i]), i);
            }
        }
        """
    elif vectorized and is_fp32:
        scan_body = r"""
        const bool aligned16 = coastline_ptr_aligned16(row_ptr);
        if (aligned16) {
            for (uint i0 = start + tid * 4u; i0 < stop; i0 += 1024u) {
                if (i0 + 4u <= stop) {
                    float4 blk = coastline_load_vec4_f32(row_ptr + i0);
                    coastline_top2_insert(v1, i1, v2, i2, blk.x, i0 + 0u);
                    coastline_top2_insert(v1, i1, v2, i2, blk.y, i0 + 1u);
                    coastline_top2_insert(v1, i1, v2, i2, blk.z, i0 + 2u);
                    coastline_top2_insert(v1, i1, v2, i2, blk.w, i0 + 3u);
                } else {
                    for (uint i = i0; i < stop; ++i) {
                        coastline_top2_insert(v1, i1, v2, i2, static_cast<float>(row_ptr[i]), i);
                    }
                }
            }
        } else {
            for (uint i = start + tid; i < stop; i += 256u) {
                coastline_top2_insert(v1, i1, v2, i2, static_cast<float>(row_ptr[i]), i);
            }
        }
        """
    else:
        scan_body = r"""
        for (uint i = start + tid; i < stop; i += 256u) {
            coastline_top2_insert(v1, i1, v2, i2, static_cast<float>(row_ptr[i]), i);
        }
        """

    source = f"""
        const uint tid = thread_position_in_threadgroup.x; // 0..255
        const uint lane = thread_index_in_simdgroup;       // 0..31
        const uint sg = simdgroup_index_in_threadgroup;    // 0..7
        const uint part = threadgroup_position_in_grid.x;  // 0..parts-1
        const uint row = threadgroup_position_in_grid.y;   // 0..R-1

        const uint V = uint(logits_shape[1]);
        const uint limit = uint(bounds[0]);
        const uint parts = (limit + uint(CHUNK) - 1u) / uint(CHUNK);
        const uint start = part * uint(CHUNK);
        const uint stop = min(limit, start + uint(CHUNK));
        auto row_ptr = logits + ulong(row) * ulong(V);

        float v1 = as_type<float>(0xFF800000u);
        uint  i1 = 0xFFFFFFFFu;
        float v2 = as_type<float>(0xFF800000u);
        uint  i2 = 0xFFFFFFFFu;
{scan_body}
        // Intra-SIMD-group top-2 reduction (32 lanes -> lane 0)
        #pragma unroll
        for (ushort offset = 16u; offset > 0u; offset >>= 1u) {{
            float ov1 = metal::simd_shuffle_down(v1, offset);
            uint  oi1 = metal::simd_shuffle_down(i1, offset);
            float ov2 = metal::simd_shuffle_down(v2, offset);
            uint  oi2 = metal::simd_shuffle_down(i2, offset);
            coastline_top2_insert(v1, i1, v2, i2, ov1, oi1);
            coastline_top2_insert(v1, i1, v2, i2, ov2, oi2);
        }}

        // Cross-SIMD-group reduction (8 SGs -> lane 0 of SG 0)
        threadgroup float sg_v1[8];
        threadgroup uint  sg_i1[8];
        threadgroup float sg_v2[8];
        threadgroup uint  sg_i2[8];
        if (lane == 0u) {{
            sg_v1[sg] = v1;
            sg_i1[sg] = i1;
            sg_v2[sg] = v2;
            sg_i2[sg] = i2;
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg == 0u) {{
            float rv1 = (lane < 8u) ? sg_v1[lane] : as_type<float>(0xFF800000u);
            uint  ri1 = (lane < 8u) ? sg_i1[lane] : 0xFFFFFFFFu;
            float rv2 = (lane < 8u) ? sg_v2[lane] : as_type<float>(0xFF800000u);
            uint  ri2 = (lane < 8u) ? sg_i2[lane] : 0xFFFFFFFFu;
            #pragma unroll
            for (ushort offset = 4u; offset > 0u; offset >>= 1u) {{
                float ov1 = metal::simd_shuffle_down(rv1, offset);
                uint  oi1 = metal::simd_shuffle_down(ri1, offset);
                float ov2 = metal::simd_shuffle_down(rv2, offset);
                uint  oi2 = metal::simd_shuffle_down(ri2, offset);
                coastline_top2_insert(rv1, ri1, rv2, ri2, ov1, oi1);
                coastline_top2_insert(rv1, ri1, rv2, ri2, ov2, oi2);
            }}
            if (lane == 0u) {{
                const ulong out_off = ulong(row) * ulong(parts) + ulong(part);
                partial_v1[out_off] = rv1;
                partial_i1[out_off] = ri1;
                partial_v2[out_off] = rv2;
                partial_i2[out_off] = ri2;
            }}
        }}
    """
    tag = f"{'f32' if is_fp32 else 'b16'}_{'vec' if vectorized else 'scl'}"
    return mx.fast.metal_kernel(
        name=f"coastline_parallel_argmax_top2_partial_{tag}",
        input_names=["logits", "bounds"],
        output_names=["partial_v1", "partial_i1", "partial_v2", "partial_i2"],
        source=source,
        header=_ARGMAX_HEADER,
        ensure_row_contiguous=True,
    )


@functools.lru_cache(maxsize=1)
def _get_parallel_argmax_top2_final_kernel():
    """Pass 2 of top-2 argmax: 1 SIMD-group/row (`TPB=32`) -> `(out_idx, out_v1, out_v2)`."""
    source = r"""
        const uint lane = thread_index_in_simdgroup;      // 0..31
        const uint row = threadgroup_position_in_grid.y;  // 0..R-1
        const uint parts = uint(partial_v1_shape[1]);

        auto row_v1 = partial_v1 + ulong(row) * ulong(parts);
        auto row_i1 = partial_i1 + ulong(row) * ulong(parts);
        auto row_v2 = partial_v2 + ulong(row) * ulong(parts);
        auto row_i2 = partial_i2 + ulong(row) * ulong(parts);

        float v1 = as_type<float>(0xFF800000u);
        uint  i1 = 0xFFFFFFFFu;
        float v2 = as_type<float>(0xFF800000u);
        uint  i2 = 0xFFFFFFFFu;

        for (uint p = lane; p < parts; p += 32u) {
            coastline_top2_insert(v1, i1, v2, i2, row_v1[p], row_i1[p]);
            coastline_top2_insert(v1, i1, v2, i2, row_v2[p], row_i2[p]);
        }

        #pragma unroll
        for (ushort offset = 16u; offset > 0u; offset >>= 1u) {
            float ov1 = metal::simd_shuffle_down(v1, offset);
            uint  oi1 = metal::simd_shuffle_down(i1, offset);
            float ov2 = metal::simd_shuffle_down(v2, offset);
            uint  oi2 = metal::simd_shuffle_down(i2, offset);
            coastline_top2_insert(v1, i1, v2, i2, ov1, oi1);
            coastline_top2_insert(v1, i1, v2, i2, ov2, oi2);
        }

        if (lane == 0u) {
            out_idx[row] = i1;
            out_v1[row] = v1;
            out_v2[row] = v2;
        }
    """
    return mx.fast.metal_kernel(
        name="coastline_parallel_argmax_top2_final",
        input_names=["partial_v1", "partial_i1", "partial_v2", "partial_i2"],
        output_names=["out_idx", "out_v1", "out_v2"],
        source=source,
        header=_ARGMAX_HEADER,
        ensure_row_contiguous=True,
    )


def _fallback_argmax_top2(
    logits: mx.array,
    eff_axis: int,
    keepdims: bool,
    valid_vocab: Optional[int],
) -> Tuple[mx.array, mx.array, mx.array]:
    src = _slice_axis_prefix(logits, eff_axis, _resolve_valid_vocab(int(logits.shape[eff_axis]), valid_vocab))
    orig_shape = tuple(int(s) for s in src.shape)
    scan_v = orig_shape[eff_axis]
    out_shape = (*orig_shape[:eff_axis], 1, *orig_shape[eff_axis + 1 :]) if keepdims else (
        *orig_shape[:eff_axis],
        *orig_shape[eff_axis + 1 :],
    )

    top1_idx = mx.argmax(src, axis=eff_axis, keepdims=True).astype(mx.uint32)
    src_f32 = src.astype(mx.float32)
    top1_val = mx.take_along_axis(src_f32, top1_idx.astype(mx.int32), axis=eff_axis)
    if scan_v <= 1:
        top2_val = mx.full(top1_val.shape, -float("inf"), dtype=mx.float32)
    else:
        pos_shape = [1] * src.ndim
        pos_shape[eff_axis] = scan_v
        pos = mx.arange(scan_v, dtype=mx.uint32).reshape(pos_shape)
        masked = mx.where(
            pos == top1_idx,
            mx.array(-float("inf"), dtype=mx.float32),
            src_f32,
        )
        top2_idx = mx.argmax(masked, axis=eff_axis, keepdims=True).astype(mx.int32)
        top2_val = mx.take_along_axis(masked, top2_idx, axis=eff_axis)
    return (
        top1_idx.reshape(out_shape),
        top1_val.reshape(out_shape),
        top2_val.reshape(out_shape),
    )


def parallel_argmax_top2(
    logits: mx.array,
    axis: int = -1,
    keepdims: bool = False,
    *,
    valid_vocab: Optional[int] = None,
) -> Tuple[mx.array, mx.array, mx.array]:
    """Single-DRAM-read multi-TG parallel argmax + top-2 returning `(top1_idx, top1_val, top2_val)`.

    - `top1_idx`: `uint32` matching `parallel_argmax(logits, axis=axis, keepdims=keepdims, valid_vocab=valid_vocab)`
      bit-for-bit (lowest-index tie-breaking, `-inf`, and lowest-index NaN semantics).
    - `top1_val`: `float32` value at `top1_idx`.
    - `top2_val`: `float32` runner-up logit value (`-inf` if `scan_v == 1`).
    - When `valid_vocab` is provided, scans only `0 ..< valid_vocab` with zero allocation/copy.
    """
    ndim = logits.ndim
    if ndim == 0:
        raise ValueError("parallel_argmax_top2 requires an array with ndim >= 1")
    eff_axis = axis + ndim if axis < 0 else axis
    if eff_axis < 0 or eff_axis >= ndim:
        raise ValueError(f"parallel_argmax_top2 axis {axis} out of range for ndim={ndim}")

    vocab = int(logits.shape[eff_axis])
    scan_v = _resolve_valid_vocab(vocab, valid_vocab)
    orig_shape: Tuple[int, ...] = tuple(int(s) for s in logits.shape)
    rows = 1
    for s in orig_shape[:-1]:
        rows *= s

    if (
        not parallel_argmax_enabled()
        or eff_axis != ndim - 1
        or logits.dtype not in (mx.float32, mx.bfloat16, mx.float16)
        or vocab <= 0
        or rows <= 0
        or rows > _MAX_GRID_ROWS
        or mx.default_device() != mx.gpu
        or not mx.metal.is_available()
    ):
        return _fallback_argmax_top2(logits, eff_axis, keepdims, valid_vocab)

    logits_2d = logits.reshape(rows, vocab)
    chunk = _resolve_argmax_chunk(rows, scan_v)
    parts = (scan_v + chunk - 1) // chunk
    is_fp32 = logits.dtype == mx.float32
    use_vec = parallel_argmax_vector_enabled()
    bounds = _get_bounds_u32(scan_v)

    k_part = _get_parallel_argmax_top2_partial_kernel(is_fp32, use_vec)
    tmpl = [("CHUNK", chunk)]
    if use_vec and not is_fp32:
        tmpl.append(("T", logits.dtype))
    partial_v1, partial_i1, partial_v2, partial_i2 = k_part(
        inputs=[logits_2d, bounds],
        template=tmpl,
        grid=(parts * _TPB, rows, 1),
        threadgroup=(_TPB, 1, 1),
        output_shapes=[(rows, parts), (rows, parts), (rows, parts), (rows, parts)],
        output_dtypes=[mx.float32, mx.uint32, mx.float32, mx.uint32],
    )

    out_shape = (*orig_shape[:-1], 1) if keepdims else orig_shape[:-1]
    if parts == 1:
        return (
            partial_i1.reshape(out_shape),
            partial_v1.reshape(out_shape),
            partial_v2.reshape(out_shape),
        )

    k_final = _get_parallel_argmax_top2_final_kernel()
    out_idx, out_v1, out_v2 = k_final(
        inputs=[partial_v1, partial_i1, partial_v2, partial_i2],
        grid=(32, rows, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[(rows,), (rows,), (rows,)],
        output_dtypes=[mx.uint32, mx.float32, mx.float32],
    )

    return (
        out_idx.reshape(out_shape),
        out_v1.reshape(out_shape),
        out_v2.reshape(out_shape),
    )


def parallel_argmax(
    logits: mx.array,
    axis: int = -1,
    keepdims: bool = False,
    *,
    valid_vocab: Optional[int] = None,
    return_top2: bool = False,
) -> Union[mx.array, Tuple[mx.array, mx.array, mx.array]]:
    """2-pass multi-TG vectorized parallel argmax over the last dimension of `logits`.

    Matches `mx.argmax(logits[..., :valid_vocab], axis=axis, keepdims=keepdims)` bit-for-bit
    (returning `uint32`), falling back to `mx.argmax` when disabled via
    `COASTLINE_PARALLEL_ARGMAX=0`, non-Metal/CPU device, non-trailing axis,
    or unsupported dtype/shape.

    When `valid_vocab` is provided, scans only `0 ..< valid_vocab` while keeping full row
    stride `V` (zero copy/allocation). When `return_top2=True`, delegates to single-pass
    `parallel_argmax_top2` returning `(top1_idx, top1_val, top2_val)`.
    """
    if return_top2:
        return parallel_argmax_top2(
            logits, axis=axis, keepdims=keepdims, valid_vocab=valid_vocab
        )

    ndim = logits.ndim
    eff_axis = axis + ndim if axis < 0 else axis
    if ndim > 0 and 0 <= eff_axis < ndim and valid_vocab is not None:
        scan_v = _resolve_valid_vocab(int(logits.shape[eff_axis]), valid_vocab)
    elif ndim > 0 and 0 <= eff_axis < ndim:
        scan_v = int(logits.shape[eff_axis])
    else:
        scan_v = 0

    if (
        not parallel_argmax_enabled()
        or ndim == 0
        or eff_axis != ndim - 1
        or logits.dtype not in (mx.float32, mx.bfloat16, mx.float16)
        or mx.default_device() != mx.gpu
        or not mx.metal.is_available()
    ):
        src = (
            _slice_axis_prefix(logits, eff_axis, scan_v)
            if (ndim > 0 and 0 <= eff_axis < ndim and valid_vocab is not None)
            else logits
        )
        return mx.argmax(src, axis=axis, keepdims=keepdims)

    orig_shape: Tuple[int, ...] = tuple(int(s) for s in logits.shape)
    vocab = orig_shape[-1]
    rows = 1
    for s in orig_shape[:-1]:
        rows *= s
    if vocab <= 0 or rows <= 0 or rows > _MAX_GRID_ROWS:
        src = _slice_axis_prefix(logits, eff_axis, scan_v) if valid_vocab is not None else logits
        return mx.argmax(src, axis=axis, keepdims=keepdims)

    logits_2d = logits.reshape(rows, vocab)
    chunk = _resolve_argmax_chunk(rows, scan_v)
    parts = (scan_v + chunk - 1) // chunk
    is_fp32 = logits.dtype == mx.float32
    use_vec = parallel_argmax_vector_enabled()
    bounds = _get_bounds_u32(scan_v)

    k_part = _get_parallel_argmax_partial_kernel(is_fp32, use_vec)
    tmpl = [("CHUNK", chunk)]
    if use_vec and not is_fp32:
        tmpl.append(("T", logits.dtype))
    partial_vals, partial_idx = k_part(
        inputs=[logits_2d, bounds],
        template=tmpl,
        grid=(parts * _TPB, rows, 1),
        threadgroup=(_TPB, 1, 1),
        output_shapes=[(rows, parts), (rows, parts)],
        output_dtypes=[mx.float32, mx.uint32],
    )

    out_shape = (*orig_shape[:-1], 1) if keepdims else orig_shape[:-1]
    if parts == 1:
        return partial_idx.reshape(out_shape)

    k_final = _get_parallel_argmax_final_kernel()
    out_1d = k_final(
        inputs=[partial_vals, partial_idx],
        grid=(32, rows, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[(rows,)],
        output_dtypes=[mx.uint32],
    )[0]

    return out_1d.reshape(out_shape)


# ==============================================================================
# 3. Vectorized 2-Pass Parallel Top-K (K <= 32)
# ==============================================================================


@functools.lru_cache(maxsize=None)
def _get_parallel_topk_partial_kernel(
    sanitize_nonfinite: bool, is_fp32: bool, vectorized: bool
):
    """Pass 1 of 2-pass multi-TG top-K (`K <= 32`): `parts = ceil(limit / 4096)` TGs/row x 8 SGs.

    Each SIMD-group maintains its exact running descending Top-32 across its 32 lanes using
    16-byte vectorized loads (`uint4` for 8x bf16/fp16, `float4` for 4x fp32) + `simd_any`
    fast-skip + warp bitonic sort/merge (0 TGmem during scan), with exact scalar fallback
    for unaligned rows and tail elements.
    """
    sanitize_line = (
        "if ((as_type<uint>(v) & 0x7F800000u) == 0x7F800000u) { v = as_type<float>(0xFF800000u); }"
        if sanitize_nonfinite
        else ""
    )
    scalar_loop = f"""
        if (sg_base + 512u <= limit) {{
            for (uint s = 0u; s < 16u; ++s) {{
                uint idx = sg_base + s * 32u + lane;
                float v = static_cast<float>(row_ptr[idx]);
                {sanitize_line}
                bool beats = coastline_topk_better(v, idx, thresh_v, thresh_i);
                if (metal::simd_any(beats)) {{
                    float cv = beats ? v : as_type<float>(0xFF800000u);
                    uint cix = beats ? idx : 0xFFFFFFFFu;
                    coastline_bitonic_sort_asc_32(cv, cix, lane);
                    if (coastline_topk_better(cv, cix, top_val, top_idx)) {{
                        top_val = cv;
                        top_idx = cix;
                    }}
                    coastline_bitonic_merge_desc_32(top_val, top_idx, lane);
                    thresh_v = metal::simd_shuffle(top_val, ushort(k_val - 1u));
                    thresh_i = metal::simd_shuffle(top_idx, ushort(k_val - 1u));
                }}
            }}
        }} else {{
            for (uint s = 0u; s < 16u; ++s) {{
                uint idx = sg_base + s * 32u + lane;
                float v = as_type<float>(0xFF800000u);
                uint ci = 0xFFFFFFFFu;
                if (idx < limit) {{
                    v = static_cast<float>(row_ptr[idx]);
                    {sanitize_line}
                    ci = idx;
                }}
                bool beats = coastline_topk_better(v, ci, thresh_v, thresh_i);
                if (metal::simd_any(beats)) {{
                    float cv = beats ? v : as_type<float>(0xFF800000u);
                    uint cix = beats ? ci : 0xFFFFFFFFu;
                    coastline_bitonic_sort_asc_32(cv, cix, lane);
                    if (coastline_topk_better(cv, cix, top_val, top_idx)) {{
                        top_val = cv;
                        top_idx = cix;
                    }}
                    coastline_bitonic_merge_desc_32(top_val, top_idx, lane);
                    thresh_v = metal::simd_shuffle(top_val, ushort(k_val - 1u));
                    thresh_i = metal::simd_shuffle(top_idx, ushort(k_val - 1u));
                }}
            }}
        }}
    """

    if vectorized and not is_fp32:
        scan_body = f"""
        const bool aligned16 = coastline_ptr_aligned16(row_ptr);
        if (aligned16) {{
            for (uint s = 0u; s < 2u; ++s) {{
                uint i0 = sg_base + s * 256u + lane * 8u;
                float vals[8];
                uint  idxs[8];
                bool any_beats = false;
                if (i0 + 8u <= limit) {{
                    coastline_f32x8 blk = coastline_load_vec8_16b<T>(row_ptr + i0);
                    #pragma unroll
                    for (uint e = 0u; e < 8u; ++e) {{
                        float v = blk.v[e];
                        {sanitize_line}
                        vals[e] = v;
                        idxs[e] = i0 + e;
                        if (coastline_topk_better(v, idxs[e], thresh_v, thresh_i)) {{
                            any_beats = true;
                        }}
                    }}
                }} else {{
                    #pragma unroll
                    for (uint e = 0u; e < 8u; ++e) {{
                        uint idx = i0 + e;
                        if (idx < limit) {{
                            float v = static_cast<float>(row_ptr[idx]);
                            {sanitize_line}
                            vals[e] = v;
                            idxs[e] = idx;
                            if (coastline_topk_better(v, idx, thresh_v, thresh_i)) {{
                                any_beats = true;
                            }}
                        }} else {{
                            vals[e] = as_type<float>(0xFF800000u);
                            idxs[e] = 0xFFFFFFFFu;
                        }}
                    }}
                }}
                if (metal::simd_any(any_beats)) {{
                    #pragma unroll
                    for (uint e = 0u; e < 8u; ++e) {{
                        float v = vals[e];
                        uint ci = idxs[e];
                        bool beats = coastline_topk_better(v, ci, thresh_v, thresh_i);
                        if (metal::simd_any(beats)) {{
                            float cv = beats ? v : as_type<float>(0xFF800000u);
                            uint cix = beats ? ci : 0xFFFFFFFFu;
                            coastline_bitonic_sort_asc_32(cv, cix, lane);
                            if (coastline_topk_better(cv, cix, top_val, top_idx)) {{
                                top_val = cv;
                                top_idx = cix;
                            }}
                            coastline_bitonic_merge_desc_32(top_val, top_idx, lane);
                            thresh_v = metal::simd_shuffle(top_val, ushort(k_val - 1u));
                            thresh_i = metal::simd_shuffle(top_idx, ushort(k_val - 1u));
                        }}
                    }}
                }}
            }}
        }} else {{
{scalar_loop}
        }}
        """
    elif vectorized and is_fp32:
        scan_body = f"""
        const bool aligned16 = coastline_ptr_aligned16(row_ptr);
        if (aligned16) {{
            for (uint s = 0u; s < 4u; ++s) {{
                uint i0 = sg_base + s * 128u + lane * 4u;
                float vals[4];
                uint  idxs[4];
                bool any_beats = false;
                if (i0 + 4u <= limit) {{
                    float4 blk = coastline_load_vec4_f32(row_ptr + i0);
                    float raw4[4] = {{blk.x, blk.y, blk.z, blk.w}};
                    #pragma unroll
                    for (uint e = 0u; e < 4u; ++e) {{
                        float v = raw4[e];
                        {sanitize_line}
                        vals[e] = v;
                        idxs[e] = i0 + e;
                        if (coastline_topk_better(v, idxs[e], thresh_v, thresh_i)) {{
                            any_beats = true;
                        }}
                    }}
                }} else {{
                    #pragma unroll
                    for (uint e = 0u; e < 4u; ++e) {{
                        uint idx = i0 + e;
                        if (idx < limit) {{
                            float v = static_cast<float>(row_ptr[idx]);
                            {sanitize_line}
                            vals[e] = v;
                            idxs[e] = idx;
                            if (coastline_topk_better(v, idx, thresh_v, thresh_i)) {{
                                any_beats = true;
                            }}
                        }} else {{
                            vals[e] = as_type<float>(0xFF800000u);
                            idxs[e] = 0xFFFFFFFFu;
                        }}
                    }}
                }}
                if (metal::simd_any(any_beats)) {{
                    #pragma unroll
                    for (uint e = 0u; e < 4u; ++e) {{
                        float v = vals[e];
                        uint ci = idxs[e];
                        bool beats = coastline_topk_better(v, ci, thresh_v, thresh_i);
                        if (metal::simd_any(beats)) {{
                            float cv = beats ? v : as_type<float>(0xFF800000u);
                            uint cix = beats ? ci : 0xFFFFFFFFu;
                            coastline_bitonic_sort_asc_32(cv, cix, lane);
                            if (coastline_topk_better(cv, cix, top_val, top_idx)) {{
                                top_val = cv;
                                top_idx = cix;
                            }}
                            coastline_bitonic_merge_desc_32(top_val, top_idx, lane);
                            thresh_v = metal::simd_shuffle(top_val, ushort(k_val - 1u));
                            thresh_i = metal::simd_shuffle(top_idx, ushort(k_val - 1u));
                        }}
                    }}
                }}
            }}
        }} else {{
{scalar_loop}
        }}
        """
    else:
        scan_body = scalar_loop

    source = f"""
        const uint lane = thread_index_in_simdgroup;       // 0..31
        const uint sg = simdgroup_index_in_threadgroup;    // 0..7
        const uint part = threadgroup_position_in_grid.x;  // 0..parts-1
        const uint row = threadgroup_position_in_grid.y;   // 0..R-1

        const uint V = uint(logits_shape[1]);
        const uint limit = uint(bounds[0]);
        const uint parts = (limit + 4095u) / 4096u;
        const uint k_val = uint(K_VAL);
        const uint sg_base = part * 4096u + sg * 512u;
        auto row_ptr = logits + ulong(row) * ulong(V);

        float top_val = as_type<float>(0xFF800000u);
        uint top_idx = 0xFFFFFFFFu;
        float thresh_v = top_val;
        uint thresh_i = top_idx;
{scan_body}
        // Cross-SG merge: 8 SGs x K elements -> SG 0 via 2 KB TG SRAM.
        threadgroup float tg_v[8][32];
        threadgroup uint tg_i[8][32];
        if (lane < k_val) {{
            tg_v[sg][lane] = top_val;
            tg_i[sg][lane] = top_idx;
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg == 0u) {{
            uint rev = 31u - lane;
            for (uint s = 1u; s < 8u; ++s) {{
                if (!coastline_topk_better(tg_v[s][0], tg_i[s][0], thresh_v, thresh_i)) {{
                    continue;
                }}
                float cv = (rev < k_val) ? tg_v[s][rev] : as_type<float>(0xFF800000u);
                uint cix = (rev < k_val) ? tg_i[s][rev] : 0xFFFFFFFFu;
                if (coastline_topk_better(cv, cix, top_val, top_idx)) {{
                    top_val = cv;
                    top_idx = cix;
                }}
                coastline_bitonic_merge_desc_32(top_val, top_idx, lane);
                thresh_v = metal::simd_shuffle(top_val, ushort(k_val - 1u));
                thresh_i = metal::simd_shuffle(top_idx, ushort(k_val - 1u));
            }}
            if (lane < k_val) {{
                const ulong out_off = (ulong(row) * ulong(parts) + ulong(part)) * ulong(k_val) + ulong(lane);
                partial_vals[out_off] = top_val;
                partial_idx[out_off] = top_idx;
            }}
        }}
    """
    tag = f"{'san' if sanitize_nonfinite else 'raw'}_{'f32' if is_fp32 else 'b16'}_{'vec' if vectorized else 'scl'}"
    return mx.fast.metal_kernel(
        name=f"coastline_parallel_topk_partial_{tag}",
        input_names=["logits", "bounds"],
        output_names=["partial_vals", "partial_idx"],
        source=source,
        header=_ARGMAX_HEADER,
        ensure_row_contiguous=True,
    )


@functools.lru_cache(maxsize=1)
def _get_parallel_topk_final_kernel():
    """Pass 2 of 2-pass multi-TG top-K: 1 SIMD-group/row merges `[R, parts, K]` -> `[R, K]` sorted descending."""
    source = r"""
        const uint lane = thread_index_in_simdgroup;      // 0..31
        const uint row = threadgroup_position_in_grid.y;  // 0..R-1
        const uint parts = uint(partial_vals_shape[1]);
        const uint k_val = uint(K_VAL);

        auto row_vals = partial_vals + ulong(row) * ulong(parts) * ulong(k_val);
        auto row_idxs = partial_idx + ulong(row) * ulong(parts) * ulong(k_val);

        float top_val = (lane < k_val) ? row_vals[lane] : as_type<float>(0xFF800000u);
        uint top_idx = (lane < k_val) ? row_idxs[lane] : 0xFFFFFFFFu;
        float thresh_v = metal::simd_shuffle(top_val, ushort(k_val - 1u));
        uint thresh_i = metal::simd_shuffle(top_idx, ushort(k_val - 1u));

        const uint rev = 31u - lane;
        for (uint p = 1u; p < parts; ++p) {
            ulong p_off = ulong(p) * ulong(k_val);
            if (!coastline_topk_better(row_vals[p_off], row_idxs[p_off], thresh_v, thresh_i)) {
                continue;
            }
            float cv = (rev < k_val) ? row_vals[p_off + ulong(rev)] : as_type<float>(0xFF800000u);
            uint cix = (rev < k_val) ? row_idxs[p_off + ulong(rev)] : 0xFFFFFFFFu;
            if (coastline_topk_better(cv, cix, top_val, top_idx)) {
                top_val = cv;
                top_idx = cix;
            }
            coastline_bitonic_merge_desc_32(top_val, top_idx, lane);
            thresh_v = metal::simd_shuffle(top_val, ushort(k_val - 1u));
            thresh_i = metal::simd_shuffle(top_idx, ushort(k_val - 1u));
        }

        if (lane < k_val) {
            const ulong out_off = ulong(row) * ulong(k_val) + ulong(lane);
            out_vals[out_off] = top_val;
            out_idx[out_off] = top_idx;
        }
    """
    return mx.fast.metal_kernel(
        name="coastline_parallel_topk_final",
        input_names=["partial_vals", "partial_idx"],
        output_names=["out_vals", "out_idx"],
        source=source,
        header=_ARGMAX_HEADER,
        ensure_row_contiguous=True,
    )


def parallel_topk(
    logits: mx.array,
    k: int = 16,
    axis: int = -1,
    *,
    sanitize_nonfinite: bool = False,
    valid_vocab: Optional[int] = None,
) -> Tuple[mx.array, mx.array]:
    """2-pass multi-TG vectorized parallel GPU top-K returning sorted `(values_f32, indices_u32)`.

    Returns the exact top-`k` `(values, indices)` along `axis` sorted in descending value order
    with exact lowest-index tie-breaking (matching `np.argsort(-x, kind="stable")[:k]`).
    Avoids MLX's full block-sort in `mx.argpartition` for `1 <= k <= 32` on Metal GPU.
    """
    k_int = int(k)
    ndim = logits.ndim
    if ndim == 0:
        raise ValueError("parallel_topk requires an array with ndim >= 1")
    eff_axis = axis + ndim if axis < 0 else axis
    if eff_axis < 0 or eff_axis >= ndim:
        raise ValueError(f"parallel_topk axis {axis} out of range for ndim={ndim}")
    vocab = int(logits.shape[eff_axis])
    scan_v = _resolve_valid_vocab(vocab, valid_vocab)
    if k_int <= 0 or k_int > scan_v:
        raise ValueError(f"parallel_topk requires 1 <= k <= {scan_v}, got k={k_int}")

    orig_shape: Tuple[int, ...] = tuple(int(s) for s in logits.shape)
    rows = 1
    for s in orig_shape[:-1]:
        rows *= s

    can_use_metal = (
        eff_axis == ndim - 1
        and k_int <= _TOPK_MAX_K
        and logits.dtype in (mx.float32, mx.bfloat16, mx.float16)
        and rows > 0
        and rows <= _MAX_GRID_ROWS
        and mx.default_device() == mx.gpu
        and mx.metal.is_available()
    )
    if not can_use_metal:
        src = _slice_axis_prefix(logits, eff_axis, scan_v) if valid_vocab is not None else logits
        x_f32 = src.astype(mx.float32)
        if sanitize_nonfinite:
            x_f32 = mx.where(mx.isfinite(x_f32), x_f32, mx.array(-float("inf"), dtype=mx.float32))
        if k_int < scan_v:
            idx = mx.argpartition(-x_f32, kth=k_int - 1, axis=eff_axis)
            sl = [slice(None)] * ndim
            sl[eff_axis] = slice(0, k_int)
            idx = idx[tuple(sl)]
            vals = mx.take_along_axis(x_f32, idx, axis=eff_axis)
        else:
            vals = x_f32
            shape_b = [1] * ndim
            shape_b[eff_axis] = scan_v
            idx = mx.broadcast_to(mx.arange(scan_v, dtype=mx.uint32).reshape(shape_b), src.shape)
        order = mx.argsort(-vals, axis=eff_axis)
        vals = mx.take_along_axis(vals, order, axis=eff_axis)
        idx = mx.take_along_axis(idx, order, axis=eff_axis).astype(mx.uint32)
        return vals, idx

    logits_2d = logits.reshape(rows, vocab)
    parts = (scan_v + _TOPK_ELEMS_PER_TG - 1) // _TOPK_ELEMS_PER_TG
    is_fp32 = logits.dtype == mx.float32
    use_vec = parallel_argmax_vector_enabled()
    bounds = _get_bounds_u32(scan_v)

    k_part = _get_parallel_topk_partial_kernel(bool(sanitize_nonfinite), is_fp32, use_vec)
    tmpl = [("K_VAL", k_int)]
    if use_vec and not is_fp32:
        tmpl.append(("T", logits.dtype))
    partial_vals, partial_idx = k_part(
        inputs=[logits_2d, bounds],
        template=tmpl,
        grid=(parts * _TPB, rows, 1),
        threadgroup=(_TPB, 1, 1),
        output_shapes=[(rows, parts, k_int), (rows, parts, k_int)],
        output_dtypes=[mx.float32, mx.uint32],
    )

    out_shape = (*orig_shape[:-1], k_int)
    if parts == 1:
        return partial_vals.reshape(out_shape), partial_idx.reshape(out_shape)

    k_final = _get_parallel_topk_final_kernel()
    out_vals, out_idx = k_final(
        inputs=[partial_vals, partial_idx],
        template=[("K_VAL", k_int)],
        grid=(32, rows, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[(rows, k_int), (rows, k_int)],
        output_dtypes=[mx.float32, mx.uint32],
    )
    return out_vals.reshape(out_shape), out_idx.reshape(out_shape)


# ==============================================================================
# 4. 3-Stage Multi-TG GPU Histogram Tail Pruner (`logits_tail_pruned`)
# ==============================================================================

_TAIL_PRUNE_HEADER = r"""
#include <metal_stdlib>
#include <metal_simdgroup>
using namespace metal;
"""


@functools.lru_cache(maxsize=1)
def _get_logits_max_split_kernel():
    """Stage 1: `SPLITS=8` TGs/row x 256 threads compute partial finite row max over `0 ..< limit`."""
    source = r"""
        const uint sp = threadgroup_position_in_grid.x;
        const uint row = threadgroup_position_in_grid.y;
        const uint t = thread_index_in_threadgroup;
        const uint sg = simdgroup_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;

        const uint V = uint(logits_shape[1]);
        const uint limit = ip[0];
        const uint j_start = uint((ulong(sp) * ulong(limit)) / ulong(SPLITS));
        const uint j_end = uint((ulong(sp + 1u) * ulong(limit)) / ulong(SPLITS));
        const ulong x_base = ulong(row) * ulong(V);

        threadgroup float sg_max[8];
        float loc = -INFINITY;
        for (uint j = j_start + t; j < j_end; j += 256u) {
            float v = float(logits[x_base + ulong(j)]);
            if (isfinite(v) && v > loc) {
                loc = v;
            }
        }
        loc = metal::simd_max(loc);
        if (lane == 0u) {
            sg_max[sg] = loc;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg == 0u) {
            float m = (lane < 8u) ? sg_max[lane] : -INFINITY;
            m = metal::max(m, metal::simd_shuffle_down(m, 4));
            m = metal::max(m, metal::simd_shuffle_down(m, 2));
            m = metal::max(m, metal::simd_shuffle_down(m, 1));
            if (lane == 0u) {
                part_max[ulong(row) * ulong(SPLITS) + ulong(sp)] = m;
            }
        }
    """
    return mx.fast.metal_kernel(
        name="coastline_logits_max_split",
        input_names=["logits", "ip"],
        output_names=["part_max"],
        source=source,
        header=_TAIL_PRUNE_HEADER,
        ensure_row_contiguous=True,
    )


@functools.lru_cache(maxsize=1)
def _get_logits_hist_split_kernel():
    """Stage 2: Each split loads the 8 partial maxes -> exact `rmax` and builds a 64-bin histogram."""
    source = r"""
        const uint sp = threadgroup_position_in_grid.x;
        const uint row = threadgroup_position_in_grid.y;
        const uint t = thread_index_in_threadgroup;

        const uint V = uint(logits_shape[1]);
        const uint limit = ip[0];
        const float cutoff = fp[0];
        const uint j_start = uint((ulong(sp) * ulong(limit)) / ulong(SPLITS));
        const uint j_end = uint((ulong(sp + 1u) * ulong(limit)) / ulong(SPLITS));
        const ulong x_base = ulong(row) * ulong(V);

        threadgroup atomic_uint hist[64];
        if (t < 64u) {
            atomic_store_explicit(&hist[t], 0u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float rmax = -INFINITY;
        for (uint s = 0u; s < uint(SPLITS); ++s) {
            float mv = part_max[ulong(row) * ulong(SPLITS) + ulong(s)];
            if (mv > rmax) {
                rmax = mv;
            }
        }
        if (isfinite(rmax)) {
            const float bw = metal::max(cutoff * (1.0f / 64.0f), 1e-6f);
            const float inv_bw = 1.0f / bw;
            const float coarse_thresh = rmax - cutoff;
            for (uint j = j_start + t; j < j_end; j += 256u) {
                float v = float(logits[x_base + ulong(j)]);
                if (isfinite(v) && v >= coarse_thresh) {
                    float d = metal::max(0.0f, rmax - v);
                    uint b = metal::min(63u, uint(d * inv_bw));
                    atomic_fetch_add_explicit(&hist[b], 1u, memory_order_relaxed);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (t < 64u) {
            part_hist[(ulong(row) * ulong(SPLITS) + ulong(sp)) * 64ul + ulong(t)] =
                atomic_load_explicit(&hist[t], memory_order_relaxed);
        }
    """
    return mx.fast.metal_kernel(
        name="coastline_logits_hist_split",
        input_names=["logits", "part_max", "ip", "fp"],
        output_names=["part_hist"],
        source=source,
        header=_TAIL_PRUNE_HEADER,
        ensure_row_contiguous=True,
    )


@functools.lru_cache(maxsize=1)
def _get_logits_gather_split_kernel():
    """Stage 3: Reduces `part_hist` into `eff_thresh` and gathers surviving candidates atomically."""
    source = r"""
        const uint sp = threadgroup_position_in_grid.x;
        const uint row = threadgroup_position_in_grid.y;
        const uint t = thread_index_in_threadgroup;

        const uint V = uint(logits_shape[1]);
        const uint limit = ip[0];
        const uint eff_k = ip[1];
        const float cutoff = fp[0];
        const uint j_start = uint((ulong(sp) * ulong(limit)) / ulong(SPLITS));
        const uint j_end = uint((ulong(sp + 1u) * ulong(limit)) / ulong(SPLITS));
        const ulong x_base = ulong(row) * ulong(V);
        const ulong o_base = ulong(row) * ulong(MAX_CANDS);

        threadgroup uint hsum[64];
        threadgroup float eff_thresh;
        threadgroup float row_rmax;
        threadgroup uint row_overflow;
        if (t < 64u) {
            uint s = 0u;
            for (uint k = 0u; k < uint(SPLITS); ++k) {
                s += part_hist[(ulong(row) * ulong(SPLITS) + ulong(k)) * 64ul + ulong(t)];
            }
            hsum[t] = s;
        }
        if (t == 0u) {
            float rm = -INFINITY;
            for (uint k = 0u; k < uint(SPLITS); ++k) {
                float mv = part_max[ulong(row) * ulong(SPLITS) + ulong(k)];
                if (mv > rm) {
                    rm = mv;
                }
            }
            row_rmax = rm;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float rmax = row_rmax;
        if (!isfinite(rmax)) {
            return;
        }

        if (t == 0u) {
            const float bw = metal::max(cutoff * (1.0f / 64.0f), 1e-6f);
            const float coarse_thresh = rmax - cutoff;
            const float eps = metal::max(1e-4f, 1e-4f * metal::fabs(rmax));
            uint cum = 0u;
            float chosen = coarse_thresh;
            uint ov = 0u;
            if (eff_k > 0u) {
                for (uint b = 0u; b < 64u; ++b) {
                    cum += hsum[b];
                    if (cum >= eff_k) {
                        chosen = (b == 63u) ? coarse_thresh : (rmax - float(b + 1u) * bw - eps);
                        break;
                    }
                }
            } else {
                for (uint b = 0u; b < 64u; ++b) {
                    cum += hsum[b];
                }
                if (cum > uint(MAX_CANDS)) {
                    ov = 1u;
                    if (sp == 0u) {
                        // Signal exact overflow count (`cum >= MAX_CANDS + 1`) and short-circuit gather
                        // so pure top_p/cutoff mode falls back to exact full-row sampling without truncation.
                        out_counts[row] = cum;
                    }
                }
            }
            eff_thresh = chosen;
            row_overflow = ov;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (row_overflow != 0u) {
            return;
        }

        const float thresh = eff_thresh;
        device atomic_uint* row_cnt = (device atomic_uint*)(out_counts + row);
        for (uint j = j_start + t; j < j_end; j += 256u) {
            float v = float(logits[x_base + ulong(j)]);
            if (isfinite(v) && v >= thresh) {
                uint pos = atomic_fetch_add_explicit(row_cnt, 1u, memory_order_relaxed);
                if (pos < uint(MAX_CANDS)) {
                    out_ids[o_base + ulong(pos)] = int(j);
                    out_vals[o_base + ulong(pos)] = v;
                }
            }
        }
    """
    return mx.fast.metal_kernel(
        name="coastline_logits_gather_split",
        input_names=["logits", "part_max", "part_hist", "ip", "fp"],
        output_names=["out_ids", "out_vals", "out_counts"],
        source=source,
        header=_TAIL_PRUNE_HEADER,
        ensure_row_contiguous=True,
    )


def _resolve_tail_prune_params(
    *,
    scan_v: int,
    top_k: int,
    temp: float,
    presence_penalty: float,
    seen_len: int,
    max_cands: int,
) -> Tuple[float, int, bool]:
    """Compute exact `(cutoff, eff_k, eligible)` for `logits_tail_pruned`.

    Bounds:
      - `penalty == 0`: `cutoff = 14.0 * max(temp, 1e-5)`, `eff_k = min(top_k, scan_v)` (or `1` if greedy).
      - `penalty > 0, temp <= 0`: `cutoff = penalty + 1e-3`, `eff_k = min(1 + seen_len, scan_v)`.
      - `penalty > 0, temp > 0, top_k > 0`: `cutoff = 14.0 * max(temp, 1e-5) + penalty`,
        `eff_k = min(top_k + seen_len, scan_v)`.
      - `penalty < 0`, non-finite penalty, `eff_k > max_cands`, or `(penalty > 0, seen_len > 0,
        temp > 0, top_k <= 0)`: returns `eligible = False` so caller falls back cleanly.
    """
    pen = float(presence_penalty or 0.0)
    t = float(temp)
    tk = max(0, int(top_k))
    sl = max(0, int(seen_len))
    mc = int(max_cands)

    if not math.isfinite(pen) or pen < 0.0:
        return 0.0, 0, False

    if pen == 0.0:
        cutoff = 14.0 * max(t, 1e-5)
        if t <= 0.0:
            eff_k = min(tk if tk > 0 else 1, scan_v)
        else:
            eff_k = min(tk, scan_v) if tk > 0 else 0
        if eff_k > mc:
            return cutoff, eff_k, False
        return cutoff, eff_k, True

    # pen > 0.0
    if t <= 0.0:
        cutoff = pen + 1e-3
        padded = 1 + sl
        if padded > mc:
            return cutoff, padded, False
        return cutoff, min(padded, scan_v), True

    # pen > 0.0 and t > 0.0
    if tk > 0:
        cutoff = 14.0 * max(t, 1e-5) + pen
        padded = tk + sl
        if padded > mc:
            return cutoff, padded, False
        return cutoff, min(padded, scan_v), True

    # pen > 0.0, t > 0.0, top_k == 0
    if sl == 0:
        return 14.0 * max(t, 1e-5), 0, True
    # Tightening the histogram at `max_cands` when `eff_k == 0` could drop unseen tokens
    # whose post-penalty logits outrank penalized bin-0 tokens -> signal fallback.
    return 14.0 * max(t, 1e-5) + pen, 0, False


def _fallback_logits_tail_pruned(
    logits_2d: mx.array,
    *,
    scan_v: int,
    cutoff: float,
    eff_k: int,
    max_cands: int,
) -> Tuple[mx.array, mx.array, mx.array, mx.array]:
    """Exact CPU/NumPy reference mirror of the 3-stage 64-bin histogram tail pruner."""
    arr = np.asarray(logits_2d[:, :scan_v].astype(mx.float32), dtype=np.float32)
    rows = int(arr.shape[0])
    out_ids = np.zeros((rows, max_cands), dtype=np.int32)
    out_vals = np.zeros((rows, max_cands), dtype=np.float32)
    out_counts = np.zeros((rows,), dtype=np.int32)

    bw = max(float(cutoff) * (1.0 / 64.0), 1e-6)
    inv_bw = 1.0 / bw
    overflow = False

    for r in range(rows):
        row = arr[r]
        finite_mask = np.isfinite(row)
        if not np.any(finite_mask):
            out_counts[r] = 0
            continue
        rmax = float(np.max(row[finite_mask]))
        coarse_thresh = rmax - float(cutoff)
        coarse_mask = finite_mask & (row >= coarse_thresh)
        coarse_idx = np.flatnonzero(coarse_mask)
        if coarse_idx.size == 0:
            out_counts[r] = 0
            continue

        coarse_vals = row[coarse_idx]
        d = np.maximum(0.0, rmax - coarse_vals)
        bins = np.minimum(63, (d * inv_bw).astype(np.int64))
        hsum = np.bincount(bins, minlength=64)

        eps = max(1e-4, 1e-4 * abs(rmax))
        chosen = coarse_thresh
        if eff_k > 0:
            cum = 0
            for b in range(64):
                cum += int(hsum[b])
                if cum >= eff_k:
                    chosen = coarse_thresh if b == 63 else (rmax - float(b + 1) * bw - eps)
                    break
        else:
            total_cum = int(np.sum(hsum))
            if total_cum > max_cands:
                out_counts[r] = total_cum
                overflow = True
                continue

        keep_mask = finite_mask & (row >= chosen)
        keep_idx = np.flatnonzero(keep_mask)
        cnt = int(keep_idx.size)
        out_counts[r] = cnt
        if cnt > max_cands:
            overflow = True
        take = min(cnt, max_cands)
        if take > 0:
            out_ids[r, :take] = keep_idx[:take].astype(np.int32)
            out_vals[r, :take] = row[keep_idx[:take]]

    return (
        mx.array(out_ids, dtype=mx.int32),
        mx.array(out_vals, dtype=mx.float32),
        mx.array(out_counts, dtype=mx.int32),
        mx.array(overflow, dtype=mx.bool_),
    )


def logits_tail_pruned(
    logits: mx.array,
    *,
    top_k: int = 0,
    temp: float = 1.0,
    presence_penalty: float = 0.0,
    seen_len: int = 0,
    valid_vocab: Optional[int] = None,
    max_cands: int = _TAIL_PRUNE_DEFAULT_MAX_CANDS,
) -> Tuple[mx.array, mx.array, mx.array, mx.array]:
    """3-stage multi-TG GPU histogram tail pruner returning `(cand_ids, cand_vals, cand_counts, overflow)`.

    Port of `oxil`'s `op_logits_tail_pruned` (`SPLITS=8` TGs/row, 256 threads/TG, 64-bin
    histogram, `MAX_CANDS=4096`) with zero-copy `valid_vocab` bounds check.

    Returns lazy MLX arrays so callers can batch `mx.eval(...)` with verify taps in ONE sync:
      - `cand_ids`: `[R, max_cands]` `int32`
      - `cand_vals`: `[R, max_cands]` `float32`
      - `cand_counts`: `[R]` `int32` (exact gathered candidate count; `> max_cands` indicates overflow)
      - `overflow`: `()` `bool` (`True` if any row exceeded `max_cands` OR if pruning is ineligible,
        such as `presence_penalty < 0`, `eff_k > max_cands`, or `penalty > 0, seen_len > 0,
        temp > 0, top_k <= 0`).
    """
    if logits.ndim < 1:
        raise ValueError("logits_tail_pruned requires an array with ndim >= 1")
    mc = int(max_cands)
    if mc <= 0:
        raise ValueError(f"logits_tail_pruned requires max_cands > 0, got {mc}")

    orig_shape: Tuple[int, ...] = tuple(int(s) for s in logits.shape)
    vocab = orig_shape[-1]
    if vocab <= 0:
        raise ValueError(f"logits_tail_pruned requires vocab > 0, got {vocab}")
    scan_v = _resolve_valid_vocab(vocab, valid_vocab)
    rows = 1
    for s in orig_shape[:-1]:
        rows *= s
    if rows <= 0:
        return (
            mx.zeros((0, mc), dtype=mx.int32),
            mx.zeros((0, mc), dtype=mx.float32),
            mx.zeros((0,), dtype=mx.int32),
            mx.array(False, dtype=mx.bool_),
        )

    cutoff, eff_k, eligible = _resolve_tail_prune_params(
        scan_v=scan_v,
        top_k=top_k,
        temp=temp,
        presence_penalty=presence_penalty,
        seen_len=seen_len,
        max_cands=mc,
    )
    if not eligible:
        return (
            mx.zeros((rows, mc), dtype=mx.int32),
            mx.zeros((rows, mc), dtype=mx.float32),
            mx.full((rows,), mc + 1, dtype=mx.int32),
            mx.array(True, dtype=mx.bool_),
        )

    logits_2d = logits.reshape(rows, vocab)
    can_use_metal = (
        logits.dtype in (mx.float32, mx.bfloat16, mx.float16)
        and rows <= _MAX_GRID_ROWS
        and mx.default_device() == mx.gpu
        and mx.metal.is_available()
    )
    if not can_use_metal:
        return _fallback_logits_tail_pruned(
            logits_2d,
            scan_v=scan_v,
            cutoff=cutoff,
            eff_k=eff_k,
            max_cands=mc,
        )

    ip = mx.array([int(scan_v), int(eff_k)], dtype=mx.uint32)
    fp = mx.array([float(cutoff)], dtype=mx.float32)

    k_max = _get_logits_max_split_kernel()
    k_hist = _get_logits_hist_split_kernel()
    k_gather = _get_logits_gather_split_kernel()

    splits = _TAIL_PRUNE_SPLITS
    grid = (256 * splits, rows, 1)
    tg = (256, 1, 1)

    part_max = k_max(
        inputs=[logits_2d, ip],
        template=[("SPLITS", splits)],
        grid=grid,
        threadgroup=tg,
        output_shapes=[(rows, splits)],
        output_dtypes=[mx.float32],
    )[0]

    part_hist = k_hist(
        inputs=[logits_2d, part_max, ip, fp],
        template=[("SPLITS", splits)],
        grid=grid,
        threadgroup=tg,
        output_shapes=[(rows, splits, 64)],
        output_dtypes=[mx.uint32],
    )[0]

    out_ids, out_vals, out_counts_u32 = k_gather(
        inputs=[logits_2d, part_max, part_hist, ip, fp],
        template=[("SPLITS", splits), ("MAX_CANDS", mc)],
        grid=grid,
        threadgroup=tg,
        output_shapes=[(rows, mc), (rows, mc), (rows,)],
        output_dtypes=[mx.int32, mx.float32, mx.uint32],
        init_value=0.0,
    )
    out_counts = out_counts_u32.astype(mx.int32)
    overflow = mx.any(out_counts > mx.array(mc, dtype=mx.int32))
    return out_ids, out_vals, out_counts, overflow


__all__ = [
    "QWEN4_VOCAB_SIZE",
    "QWEN4_VALID_VOCAB",
    "parallel_argmax",
    "parallel_argmax_top2",
    "parallel_argmax_enabled",
    "parallel_argmax_vector_enabled",
    "qwen4_mask_reserved_enabled",
    "qwen4_valid_vocab",
    "parallel_topk",
    "logits_tail_pruned",
]
