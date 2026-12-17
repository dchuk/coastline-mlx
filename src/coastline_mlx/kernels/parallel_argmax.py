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
_TOPK_ELEMS_PER_TG: int = 4096
_TOPK_MAX_K: int = 32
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


@functools.lru_cache(maxsize=None)
def _get_parallel_topk_partial_kernel(sanitize_nonfinite: bool):
    """Pass 1 of 2-pass multi-TG top-K (`K <= 32`): `parts = ceil(V / 4096)` TGs/row x 8 SGs.

    Each SIMD-group maintains its exact running descending Top-32 across its 32 lanes using
    `simd_any(beats)` fast-skip + warp bitonic sort/merge (0 TGmem during scan), then merges
    all 8 SGs into `[R, parts, K]` sorted descending `(val desc, idx asc)` via 2 KB TGmem.
    """
    sanitize_line = (
        "if ((as_type<uint>(v) & 0x7F800000u) == 0x7F800000u) { v = as_type<float>(0xFF800000u); }"
        if sanitize_nonfinite
        else ""
    )
    source = f"""
        const uint lane = thread_index_in_simdgroup;       // 0..31
        const uint sg = simdgroup_index_in_threadgroup;    // 0..7
        const uint part = threadgroup_position_in_grid.x;  // 0..parts-1
        const uint row = threadgroup_position_in_grid.y;   // 0..R-1

        const uint V = uint(logits_shape[1]);
        const uint parts = (V + 4095u) / 4096u;
        const uint k_val = uint(K_VAL);
        const uint sg_base = part * 4096u + sg * 512u;
        auto row_ptr = logits + ulong(row) * ulong(V);

        float top_val = as_type<float>(0xFF800000u);
        uint top_idx = 0xFFFFFFFFu;
        float thresh_v = top_val;
        uint thresh_i = top_idx;

        if (sg_base + 512u <= V) {{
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
                if (idx < V) {{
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
    return mx.fast.metal_kernel(
        name=f"coastline_parallel_topk_partial_{'san' if sanitize_nonfinite else 'raw'}",
        input_names=["logits"],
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
) -> Tuple[mx.array, mx.array]:
    """2-pass multi-TG parallel GPU top-K returning sorted `(values_f32, indices_u32)`.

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
    if k_int <= 0 or k_int > vocab:
        raise ValueError(f"parallel_topk requires 1 <= k <= {vocab}, got k={k_int}")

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
        x_f32 = logits.astype(mx.float32)
        if sanitize_nonfinite:
            x_f32 = mx.where(mx.isfinite(x_f32), x_f32, mx.array(-float("inf"), dtype=mx.float32))
        if k_int < vocab:
            idx = mx.argpartition(-x_f32, kth=k_int - 1, axis=eff_axis)
            sl = [slice(None)] * ndim
            sl[eff_axis] = slice(0, k_int)
            idx = idx[tuple(sl)]
            vals = mx.take_along_axis(x_f32, idx, axis=eff_axis)
        else:
            vals = x_f32
            shape_b = [1] * ndim
            shape_b[eff_axis] = vocab
            idx = mx.broadcast_to(mx.arange(vocab, dtype=mx.uint32).reshape(shape_b), orig_shape)
        order = mx.argsort(-vals, axis=eff_axis)
        vals = mx.take_along_axis(vals, order, axis=eff_axis)
        idx = mx.take_along_axis(idx, order, axis=eff_axis).astype(mx.uint32)
        return vals, idx

    logits_2d = logits.reshape(rows, vocab)
    parts = (vocab + _TOPK_ELEMS_PER_TG - 1) // _TOPK_ELEMS_PER_TG

    k_part = _get_parallel_topk_partial_kernel(bool(sanitize_nonfinite))
    partial_vals, partial_idx = k_part(
        inputs=[logits_2d],
        template=[("K_VAL", k_int)],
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


__all__ = [
    "parallel_argmax",
    "parallel_argmax_enabled",
    "parallel_topk",
]
