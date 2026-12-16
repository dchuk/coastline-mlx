"""2-Pass Multi-Threadgroup Parallel ArgMax Metal Kernel for Large Vocabularies.

MLX's built-in `mx.argmax` over a single 248,320-element vocabulary row dispatches
only 1 threadgroup (leaving 13/14 GPU cores idle on Apple M1 Pro). This module
splits each row into `parts = ceil(V / 8192)` threadgroups (~31 TGs/row at
`V = 248,320`, `TPB = 256`, 32 elements/thread) in Pass 1 and reduces the tiny
`[R, parts]` partials in 1 SIMD-group/row in Pass 2.

Guarantees 100% bit-exact parity with `mx.argmax(logits, axis=-1)` across
`float32`, `bfloat16`, and `float16`, including lowest-index tie-breaking,
all-`-inf` rows, and lowest-index NaN semantics.

Controlled dynamically by `COASTLINE_PARALLEL_ARGMAX` (default `"1"`).
"""

from __future__ import annotations

import functools
import os
from typing import Tuple

import mlx.core as mx

_ELEMS_PER_TG: int = 8192
_TPB: int = 256
_MAX_GRID_ROWS: int = 65535

_ARGMAX_HEADER = r"""
#include <metal_stdlib>
#include <metal_simdgroup>
using namespace metal;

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
"""


def parallel_argmax_enabled() -> bool:
    """Return True unless disabled via `COASTLINE_PARALLEL_ARGMAX=0`."""
    raw = os.environ.get("COASTLINE_PARALLEL_ARGMAX", "1").strip().lower()
    return raw not in ("0", "false", "no", "off")


@functools.lru_cache(maxsize=1)
def _get_parallel_argmax_partial_kernel():
    """Pass 1: `parts = ceil(V / 8192)` TGs/row x 256 threads x 32 elems/thread."""
    source = r"""
        const uint tid = thread_position_in_threadgroup.x; // 0..255
        const uint lane = thread_index_in_simdgroup;       // 0..31
        const uint sg = simdgroup_index_in_threadgroup;    // 0..7
        const uint part = threadgroup_position_in_grid.x;  // 0..parts-1
        const uint row = threadgroup_position_in_grid.y;   // 0..R-1

        const uint V = uint(logits_shape[1]);
        const uint parts = (V + 8191u) / 8192u;
        const uint base = part * 8192u;
        auto row_ptr = logits + ulong(row) * ulong(V);

        float best_val = as_type<float>(0xFF800000u);
        uint best_idx = 0xFFFFFFFFu;

        if (base + 8192u <= V) {
            uint idx0 = base + tid;
            best_val = static_cast<float>(row_ptr[idx0]);
            best_idx = idx0;
            bool best_nan = coastline_is_nan_f32(best_val);
            #pragma unroll
            for (uint s = 1u; s < 32u; ++s) {
                uint idx = idx0 + s * 256u;
                float v = static_cast<float>(row_ptr[idx]);
                bool v_nan = coastline_is_nan_f32(v);
                if (!best_nan && (v_nan || (v > best_val))) {
                    best_val = v;
                    best_idx = idx;
                    best_nan = v_nan;
                }
            }
        } else {
            for (uint s = 0u; s < 32u; ++s) {
                uint idx = base + s * 256u + tid;
                if (idx < V) {
                    float v = static_cast<float>(row_ptr[idx]);
                    if (coastline_argmax_better(v, idx, best_val, best_idx)) {
                        best_val = v;
                        best_idx = idx;
                    }
                }
            }
        }

        // Intra-SIMD-group reduction (32 lanes -> lane 0)
        #pragma unroll
        for (ushort offset = 16u; offset > 0u; offset >>= 1u) {
            float ov = metal::simd_shuffle_down(best_val, offset);
            uint oi = metal::simd_shuffle_down(best_idx, offset);
            if (coastline_argmax_better(ov, oi, best_val, best_idx)) {
                best_val = ov;
                best_idx = oi;
            }
        }

        // Cross-SIMD-group reduction (8 SGs -> lane 0 of SG 0)
        threadgroup float sg_vals[8];
        threadgroup uint sg_idxs[8];
        if (lane == 0u) {
            sg_vals[sg] = best_val;
            sg_idxs[sg] = best_idx;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg == 0u) {
            float v = (lane < 8u) ? sg_vals[lane] : as_type<float>(0xFF800000u);
            uint ix = (lane < 8u) ? sg_idxs[lane] : 0xFFFFFFFFu;
            #pragma unroll
            for (ushort offset = 4u; offset > 0u; offset >>= 1u) {
                float ov = metal::simd_shuffle_down(v, offset);
                uint oi = metal::simd_shuffle_down(ix, offset);
                if (coastline_argmax_better(ov, oi, v, ix)) {
                    v = ov;
                    ix = oi;
                }
            }
            if (lane == 0u) {
                const ulong out_off = ulong(row) * ulong(parts) + ulong(part);
                partial_vals[out_off] = v;
                partial_idx[out_off] = ix;
            }
        }
    """
    return mx.fast.metal_kernel(
        name="coastline_parallel_argmax_partial",
        input_names=["logits"],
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


def parallel_argmax(
    logits: mx.array,
    axis: int = -1,
    keepdims: bool = False,
) -> mx.array:
    """2-pass multi-TG parallel argmax over the last dimension of `logits`.

    Matches `mx.argmax(logits, axis=axis, keepdims=keepdims)` bit-for-bit
    (returning `uint32`), falling back to `mx.argmax` when disabled via
    `COASTLINE_PARALLEL_ARGMAX=0`, non-Metal/CPU device, non-trailing axis,
    or unsupported dtype/shape.
    """
    ndim = logits.ndim
    eff_axis = axis + ndim if axis < 0 else axis
    if (
        not parallel_argmax_enabled()
        or ndim == 0
        or eff_axis != ndim - 1
        or logits.dtype not in (mx.float32, mx.bfloat16, mx.float16)
        or mx.default_device() != mx.gpu
        or not mx.metal.is_available()
    ):
        return mx.argmax(logits, axis=axis, keepdims=keepdims)

    orig_shape: Tuple[int, ...] = tuple(int(s) for s in logits.shape)
    vocab = orig_shape[-1]
    rows = 1
    for s in orig_shape[:-1]:
        rows *= s
    if vocab <= 0 or rows <= 0 or rows > _MAX_GRID_ROWS:
        return mx.argmax(logits, axis=axis, keepdims=keepdims)

    logits_2d = logits.reshape(rows, vocab)
    parts = (vocab + _ELEMS_PER_TG - 1) // _ELEMS_PER_TG

    k_part = _get_parallel_argmax_partial_kernel()
    partial_vals, partial_idx = k_part(
        inputs=[logits_2d],
        grid=(parts * _TPB, rows, 1),
        threadgroup=(_TPB, 1, 1),
        output_shapes=[(rows, parts), (rows, parts)],
        output_dtypes=[mx.float32, mx.uint32],
    )

    k_final = _get_parallel_argmax_final_kernel()
    out_1d = k_final(
        inputs=[partial_vals, partial_idx],
        grid=(32, rows, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[(rows,)],
        output_dtypes=[mx.uint32],
    )[0]

    out_shape = (*orig_shape[:-1], 1) if keepdims else orig_shape[:-1]
    return out_1d.reshape(out_shape)


__all__ = [
    "parallel_argmax",
    "parallel_argmax_enabled",
]
