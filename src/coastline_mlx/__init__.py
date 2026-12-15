"""Coastline MLX — Apple Silicon sub-2.5-bit inference runtime & OpenAI server by inductive.ml."""

from __future__ import annotations

import os
import platform

# MLX's default 50 MB command-buffer threshold counts full registered MoE expert
# array element counts on every decode layer, forcing ~40 tiny Metal commits/token.
# Raising only the MB threshold (keeping MLX_MAX_OPS_PER_BUFFER=50) batches decode
# layers cleanly without letting prefill retain excessive temporary buffers.
if platform.system() == "Darwin" and platform.machine() == "arm64":
    os.environ.setdefault("MLX_MAX_MB_PER_BUFFER", "200")

from coastline_mlx.hub import (
    DEFAULT_INKLING2_MODEL_ID,
    DEFAULT_MODEL_ID,
    DEFAULT_MTP_MODEL_ID,
    DEFAULT_QWEN4_MODEL_ID,
    detect_model_arch,
    load,
    load_eos_token_ids,
    load_model_and_tokenizer,
    resolve_model_dir,
    resolve_weights_path,
)
from coastline_mlx.inkling2 import (
    CoastlineInkling2Cache,
    CoastlineInkling2Config,
    CoastlineInkling2Drafter,
    CoastlineInkling2Model,
    CoastlineVariableLinear,
    CoastlineVariableMoEProj,
    Inkling2SpecStats,
    Inkling2StreamStep,
    load_coastline_inkling2,
    load_coastline_inkling2_drafter,
    speculative_stream_generate_inkling2,
    stream_generate_inkling2,
)
from coastline_mlx.layers import (
    CoastlineQuantEmbedding,
    CoastlineQuantLinear,
    CoastlineQuantLMHead,
)
from coastline_mlx.model import (
    CoastlineDecoderLayer,
    CoastlineFullAttention,
    CoastlineGatedDeltaNet,
    CoastlineGDNCache,
    CoastlineQwen38Config,
    CoastlineQwen38Model,
    CoastlineRMSNormGated,
    CoastlineSwiGLUMLP,
    CoastlineZeroCenteredRMSNorm,
    load_coastline_27b_mlx,
    load_coastline_from_safetensors_and_config,
    rollback_hybrid_cache,
)
from coastline_mlx.mtp import (
    CoastlineMTPDrafter,
    DraftResult,
    SpeculativeStats,
    SpeculativeStep,
    StreamStep,
    build_draft_shortlist_tiles,
    exact_shortlist_rejection_step,
    load_coastline_mtp,
    sample_next_token,
    shortlist_tiles_to_row_ids,
    speculative_stream_generate,
    stream_generate_tokens,
)
from coastline_mlx.qwen4 import (
    CoastlineQwen4Cache,
    CoastlineQwen4Config,
    CoastlineQwen4Model,
    Qwen4Q4_0EngramTable,
    get_host_memory_gib,
    load_coastline_qwen4,
    resolve_engram_mode,
)

__version__ = "0.3.2"

__all__ = [
    "__version__",
    "DEFAULT_MODEL_ID",
    "DEFAULT_QWEN4_MODEL_ID",
    "DEFAULT_INKLING2_MODEL_ID",
    "DEFAULT_MTP_MODEL_ID",
    "detect_model_arch",
    "resolve_model_dir",
    "resolve_weights_path",
    "load_eos_token_ids",
    "load_model_and_tokenizer",
    "load",
    "CoastlineQuantLinear",
    "CoastlineQuantEmbedding",
    "CoastlineQuantLMHead",
    "CoastlineQwen38Config",
    "CoastlineZeroCenteredRMSNorm",
    "CoastlineRMSNormGated",
    "CoastlineFullAttention",
    "CoastlineGDNCache",
    "CoastlineGatedDeltaNet",
    "CoastlineSwiGLUMLP",
    "CoastlineDecoderLayer",
    "CoastlineQwen38Model",
    "load_coastline_from_safetensors_and_config",
    "load_coastline_27b_mlx",
    "rollback_hybrid_cache",
    "CoastlineQwen4Config",
    "CoastlineQwen4Cache",
    "CoastlineQwen4Model",
    "Qwen4Q4_0EngramTable",
    "get_host_memory_gib",
    "resolve_engram_mode",
    "load_coastline_qwen4",
    "CoastlineInkling2Config",
    "CoastlineInkling2Cache",
    "CoastlineInkling2Model",
    "CoastlineInkling2Drafter",
    "CoastlineVariableLinear",
    "CoastlineVariableMoEProj",
    "Inkling2SpecStats",
    "Inkling2StreamStep",
    "load_coastline_inkling2",
    "load_coastline_inkling2_drafter",
    "stream_generate_inkling2",
    "speculative_stream_generate_inkling2",
    "CoastlineMTPDrafter",
    "DraftResult",
    "SpeculativeStep",
    "SpeculativeStats",
    "StreamStep",
    "sample_next_token",
    "stream_generate_tokens",
    "build_draft_shortlist_tiles",
    "shortlist_tiles_to_row_ids",
    "exact_shortlist_rejection_step",
    "load_coastline_mtp",
    "speculative_stream_generate",
]
