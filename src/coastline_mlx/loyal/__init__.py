"""Native Apple Silicon MLX + Metal support for LoyalAI/loyal-6gb (GGUF TQ1_0 + Prism Hadamard)."""

from coastline_mlx.loyal.gguf_loader import (
    GGUFReader,
    build_tokenizer_from_gguf,
    is_loyal_gguf_source,
    resolve_loyal_gguf_path,
)
from coastline_mlx.loyal.model import (
    LoyalQ2KEmbedding,
    LoyalQ3KLMHead,
    LoyalQwen38Model,
    LoyalTernaryLinear,
    load_loyal_gguf,
)

DEFAULT_LOYAL_MODEL_ID: str = "LoyalAI/loyal-6gb"

__all__ = [
    "DEFAULT_LOYAL_MODEL_ID",
    "GGUFReader",
    "LoyalQ2KEmbedding",
    "LoyalQ3KLMHead",
    "LoyalQwen38Model",
    "LoyalTernaryLinear",
    "build_tokenizer_from_gguf",
    "is_loyal_gguf_source",
    "load_loyal_gguf",
    "resolve_loyal_gguf_path",
]
