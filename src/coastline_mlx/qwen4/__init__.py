"""Coastline MLX Qwen4-35B-A3B 2.41-bit inference runtime."""

from __future__ import annotations

from coastline_mlx.qwen4.basis import PowerOf2BasisMLX, get_qwen4_basis
from coastline_mlx.qwen4.decode import (
    embed_lookup_cquant_200_mlx,
    q4_0_engram_gather_mlx,
    repack_lane_soa_mlx,
    unpack_cquant_to_dense_mlx,
    unpack_soa_experts_batch_to_dense_mlx,
    unpack_soa_to_dense_mlx,
)
from coastline_mlx.qwen4.dflash import (
    DFLASH_DEFAULT_REPO_ID,
    CoastlineQwen4DFlashDrafter,
    DFlashAdaptiveController,
    DFlashConfig,
    DFlashKvRing,
    DFlashRingSnapshot,
    DFlashSpecStats,
    load_qwen4_dflash,
    speculative_stream_generate_qwen4_dflash,
)
from coastline_mlx.qwen4.model import (
    CoastlineQwen4Cache,
    CoastlineQwen4Config,
    CoastlineQwen4Model,
    Qwen4Q4_0EngramTable,
    get_host_memory_gib,
    load_coastline_qwen4,
    resolve_engram_mode,
    resolve_kv_quant,
    resolve_qwen4_weight_paths,
)
from coastline_mlx.qwen4.session import (
    AcquiredSession,
    HotSessionCheckpoint,
    HotSessionPool,
    HotSessionSlot,
    Qwen4CacheSnapshot,
    eval_qwen4_cache,
    rewind_qwen4_cache,
    snapshot_qwen4_cache,
    warmup_qwen4_engine,
)
from coastline_mlx.qwen4.tq4 import (
    TQ4KVCache,
    tq4_pack,
    tq4_qsa_attention,
    tq4_unpack,
)

__all__ = [
    "PowerOf2BasisMLX",
    "get_qwen4_basis",
    "embed_lookup_cquant_200_mlx",
    "q4_0_engram_gather_mlx",
    "repack_lane_soa_mlx",
    "unpack_cquant_to_dense_mlx",
    "unpack_soa_to_dense_mlx",
    "unpack_soa_experts_batch_to_dense_mlx",
    "CoastlineQwen4Config",
    "CoastlineQwen4Cache",
    "CoastlineQwen4Model",
    "Qwen4Q4_0EngramTable",
    "get_host_memory_gib",
    "resolve_engram_mode",
    "resolve_kv_quant",
    "resolve_qwen4_weight_paths",
    "load_coastline_qwen4",
    "TQ4KVCache",
    "tq4_pack",
    "tq4_unpack",
    "tq4_qsa_attention",
    "DFLASH_DEFAULT_REPO_ID",
    "DFlashConfig",
    "DFlashKvRing",
    "DFlashRingSnapshot",
    "CoastlineQwen4DFlashDrafter",
    "DFlashAdaptiveController",
    "DFlashSpecStats",
    "load_qwen4_dflash",
    "speculative_stream_generate_qwen4_dflash",
    "Qwen4CacheSnapshot",
    "HotSessionCheckpoint",
    "HotSessionSlot",
    "AcquiredSession",
    "HotSessionPool",
    "eval_qwen4_cache",
    "snapshot_qwen4_cache",
    "rewind_qwen4_cache",
    "warmup_qwen4_engine",
]
