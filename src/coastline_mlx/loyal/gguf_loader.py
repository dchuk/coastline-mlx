"""Streaming zero-bloat GGUF v3 reader and embedded tokenizer builder for LoyalAI/loyal-6gb."""

from __future__ import annotations

import mmap
import os
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

# GGML tensor type IDs relevant to LoyalAI/loyal-6gb
GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1
GGML_TYPE_Q2_K = 10
GGML_TYPE_Q3_K = 11
GGML_TYPE_BF16 = 30
GGML_TYPE_TQ1_0 = 34

GGML_BLOCK_SPEC: Dict[int, Tuple[int, int]] = {
    # ggml_type: (bytes_per_block, elems_per_block)
    GGML_TYPE_F32: (4, 1),
    GGML_TYPE_F16: (2, 1),
    GGML_TYPE_BF16: (2, 1),
    GGML_TYPE_Q2_K: (84, 256),
    GGML_TYPE_Q3_K: (110, 256),
    GGML_TYPE_TQ1_0: (54, 256),
}

# Exact Qwen3.5 pre-tokenizer regex from llama.cpp `LLAMA_VOCAB_PRE_TYPE_QWEN35`
QWEN35_PRETOKENIZER_REGEX = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)"
    r"|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+"
    r"|\p{N}"
    r"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*"
    r"|\s*[\r\n]+"
    r"|\s+(?!\S)"
    r"|\s+"
)


@dataclass(frozen=True)
class GGUFTensorInfo:
    name: str
    dims_ggml: Tuple[int, ...]  # GGML order (ne0 fastest -> neN outermost)
    ggml_type: int
    offset: int

    @property
    def shape_rowmajor(self) -> Tuple[int, ...]:
        """NumPy / MLX row-major shape (outermost -> innermost)."""
        return tuple(reversed(self.dims_ggml))

    @property
    def num_elements(self) -> int:
        n = 1
        for d in self.dims_ggml:
            n *= int(d)
        return n

    @property
    def nbytes(self) -> int:
        bs, bl = GGML_BLOCK_SPEC[self.ggml_type]
        return (self.num_elements // bl) * bs


def _read_str(f) -> str:
    n = struct.unpack("<Q", f.read(8))[0]
    return f.read(n).decode("utf-8", errors="replace")


def _read_val(f, vt: int, *, load_large_arrays: bool = True) -> Any:
    if vt == 0:
        return struct.unpack("<B", f.read(1))[0]
    if vt == 1:
        return struct.unpack("<b", f.read(1))[0]
    if vt == 2:
        return struct.unpack("<H", f.read(2))[0]
    if vt == 3:
        return struct.unpack("<h", f.read(2))[0]
    if vt == 4:
        return struct.unpack("<I", f.read(4))[0]
    if vt == 5:
        return struct.unpack("<i", f.read(4))[0]
    if vt == 6:
        return struct.unpack("<f", f.read(4))[0]
    if vt == 7:
        return struct.unpack("<?", f.read(1))[0]
    if vt == 8:
        return _read_str(f)
    if vt == 10:
        return struct.unpack("<Q", f.read(8))[0]
    if vt == 11:
        return struct.unpack("<q", f.read(8))[0]
    if vt == 12:
        return struct.unpack("<d", f.read(8))[0]
    if vt == 9:
        et = struct.unpack("<I", f.read(4))[0]
        cnt = struct.unpack("<Q", f.read(8))[0]
        if not load_large_arrays and cnt > 64:
            if et in (0, 1, 7):
                f.seek(cnt, 1)
                return None
            if et in (2, 3):
                f.seek(cnt * 2, 1)
                return None
            if et in (4, 5, 6):
                f.seek(cnt * 4, 1)
                return None
            if et in (10, 11, 12):
                f.seek(cnt * 8, 1)
                return None
            if et == 8:
                for _ in range(cnt):
                    n = struct.unpack("<Q", f.read(8))[0]
                    f.seek(n, 1)
                return None
        if et == 0:
            return list(f.read(cnt))
        if et == 1:
            return list(struct.unpack(f"<{cnt}b", f.read(cnt)))
        if et == 7:
            return [bool(b) for b in f.read(cnt)]
        if et == 2:
            return list(struct.unpack(f"<{cnt}H", f.read(cnt * 2)))
        if et == 3:
            return list(struct.unpack(f"<{cnt}h", f.read(cnt * 2)))
        if et == 4:
            return list(struct.unpack(f"<{cnt}I", f.read(cnt * 4)))
        if et == 5:
            return list(struct.unpack(f"<{cnt}i", f.read(cnt * 4)))
        if et == 6:
            return list(struct.unpack(f"<{cnt}f", f.read(cnt * 4)))
        if et == 10:
            return list(struct.unpack(f"<{cnt}Q", f.read(cnt * 8)))
        if et == 11:
            return list(struct.unpack(f"<{cnt}q", f.read(cnt * 8)))
        if et == 12:
            return list(struct.unpack(f"<{cnt}d", f.read(cnt * 8)))
        if et == 8:
            return [_read_str(f) for _ in range(cnt)]
        raise ValueError(f"Unsupported GGUF array element type {et}")
    raise ValueError(f"Unsupported GGUF value type {vt}")


class GGUFReader:
    """Zero-copy memory-mapped GGUF v3 reader."""

    def __init__(self, path: str | Path, *, load_tokenizer_meta: bool = True) -> None:
        self.path = Path(path).expanduser().resolve()
        self.meta: Dict[str, Any] = {}
        self.tensors: Dict[str, GGUFTensorInfo] = {}

        self._fp = open(self.path, "rb")
        magic = self._fp.read(4)
        if magic != b"GGUF":
            self._fp.close()
            raise ValueError(f"Not a GGUF file: {self.path} (magic={magic!r})")
        ver, n_tensors, n_kv = struct.unpack("<IQQ", self._fp.read(20))
        if ver < 2:
            self._fp.close()
            raise ValueError(f"Unsupported GGUF version {ver}")

        tok_keys = {"tokenizer.ggml.tokens", "tokenizer.ggml.merges", "tokenizer.ggml.token_type"}
        for _ in range(n_kv):
            k = _read_str(self._fp)
            vt = struct.unpack("<I", self._fp.read(4))[0]
            should_load = load_tokenizer_meta or (k not in tok_keys)
            val = _read_val(self._fp, vt, load_large_arrays=should_load)
            if should_load:
                self.meta[k] = val

        for _ in range(n_tensors):
            name = _read_str(self._fp)
            nd = struct.unpack("<I", self._fp.read(4))[0]
            dims = struct.unpack(f"<{nd}Q", self._fp.read(8 * nd))
            tt = struct.unpack("<I", self._fp.read(4))[0]
            off = struct.unpack("<Q", self._fp.read(8))[0]
            self.tensors[name] = GGUFTensorInfo(
                name=name, dims_ggml=dims, ggml_type=tt, offset=off
            )

        align = int(self.meta.get("general.alignment", 32))
        pos = self._fp.tell()
        self.data_start = ((pos + align - 1) // align) * align
        self._mm = mmap.mmap(self._fp.fileno(), 0, access=mmap.ACCESS_READ)

    def close(self) -> None:
        if getattr(self, "_mm", None) is not None:
            self._mm.close()
            self._mm = None
        if getattr(self, "_fp", None) is not None:
            self._fp.close()
            self._fp = None

    def __enter__(self) -> "GGUFReader":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def get_tensor_bytes(self, name: str) -> np.ndarray:
        """Zero-copy read-only uint8 numpy view of the tensor's raw bytes."""
        info = self.tensors[name]
        start = self.data_start + info.offset
        return np.frombuffer(self._mm, dtype=np.uint8, count=info.nbytes, offset=start)

    def get_tensor_f32(self, name: str) -> np.ndarray:
        info = self.tensors[name]
        assert info.ggml_type == GGML_TYPE_F32, f"Expected F32 for {name}, got {info.ggml_type}"
        start = self.data_start + info.offset
        return np.frombuffer(
            self._mm, dtype=np.float32, count=info.num_elements, offset=start
        ).reshape(info.shape_rowmajor).copy()

    def get_tensor_f16(self, name: str) -> np.ndarray:
        info = self.tensors[name]
        assert info.ggml_type == GGML_TYPE_F16, f"Expected F16 for {name}, got {info.ggml_type}"
        start = self.data_start + info.offset
        return np.frombuffer(
            self._mm, dtype=np.float16, count=info.num_elements, offset=start
        ).reshape(info.shape_rowmajor).copy()

    def get_tensor_tq1_blocks(self, name: str) -> np.ndarray:
        """Return raw `[M, K // 256, 54]` uint8 view of a TQ1_0 tensor."""
        info = self.tensors[name]
        assert info.ggml_type == GGML_TYPE_TQ1_0, f"Expected TQ1_0 for {name}, got {info.ggml_type}"
        m, k = info.shape_rowmajor
        assert k % 256 == 0
        raw = self.get_tensor_bytes(name)
        return raw.reshape(m, k // 256, 54)

    def get_prism_hadamard_signs(self) -> Dict[int, np.ndarray]:
        """Parse `prism.hadamard.sign_widths` + `sign_values` into `{width: float32[width]}`."""
        widths = self.meta.get("prism.hadamard.sign_widths") or []
        values = self.meta.get("prism.hadamard.sign_values") or []
        signs: Dict[int, np.ndarray] = {}
        off = 0
        for w in widths:
            w_int = int(w)
            arr = np.asarray(values[off : off + w_int], dtype=np.float32)
            assert arr.shape == (w_int,)
            signs[w_int] = arr
            off += w_int
        assert off == len(values), f"sign_values length mismatch: {off} != {len(values)}"
        return signs


def build_tokenizer_from_gguf(reader: GGUFReader):
    """Build a `transformers.PreTrainedTokenizerFast` directly from GGUF embedded metadata.

    Requires zero external Hugging Face downloads and matches `llama.cpp`'s `qwen35`
    BPE tokenizer and Jinja chat template token-for-token.
    """
    from tokenizers import AddedToken, Regex, Tokenizer, decoders, normalizers, pre_tokenizers
    from tokenizers.models import BPE
    from transformers import PreTrainedTokenizerFast

    tokens: List[str] = reader.meta["tokenizer.ggml.tokens"]
    merges_raw: List[str] = reader.meta["tokenizer.ggml.merges"]
    token_types: List[int] = reader.meta.get("tokenizer.ggml.token_type") or []

    vocab = {tok: idx for idx, tok in enumerate(tokens)}
    merges = [tuple(m.split(" ", 1)) for m in merges_raw]

    tok = Tokenizer(BPE(vocab=vocab, merges=merges, byte_fallback=False))
    if reader.meta.get("tokenizer.ggml.normalizer.nfc", True):
        tok.normalizer = normalizers.NFC()

    tok.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(
                pattern=Regex(QWEN35_PRETOKENIZER_REGEX),
                behavior="isolated",
                invert=False,
            ),
            pre_tokenizers.ByteLevel(
                add_prefix_space=False, trim_offsets=False, use_regex=False
            ),
        ]
    )
    tok.decoder = decoders.ByteLevel(
        add_prefix_space=False, trim_offsets=False, use_regex=False
    )

    # Register special/control tokens (GGUF token_type == 3) and user-defined tokens
    # (GGUF token_type == 4: <think>, </think>, <tool_call>, </tool_call>, <tool_response>, </tool_response>)
    special_added: List[AddedToken] = []
    user_added: List[AddedToken] = []
    for idx, ttype in enumerate(token_types):
        if ttype == 3:
            special_added.append(
                AddedToken(tokens[idx], single_word=False, lstrip=False, rstrip=False, normalized=False, special=True)
            )
        elif ttype == 4:
            user_added.append(
                AddedToken(tokens[idx], single_word=False, lstrip=False, rstrip=False, normalized=False, special=False)
            )
    if special_added:
        tok.add_special_tokens(special_added)
    if user_added:
        tok.add_tokens(user_added)

    eos_id = int(reader.meta.get("tokenizer.ggml.eos_token_id", 248046))
    bos_id = int(reader.meta.get("tokenizer.ggml.bos_token_id", 248044))
    pad_id = int(reader.meta.get("tokenizer.ggml.padding_token_id", 248044))
    chat_template = reader.meta.get("tokenizer.chat_template")

    fast_tok = PreTrainedTokenizerFast(
        tokenizer_object=tok,
        bos_token=tokens[bos_id] if 0 <= bos_id < len(tokens) else None,
        eos_token=tokens[eos_id] if 0 <= eos_id < len(tokens) else None,
        pad_token=tokens[pad_id] if 0 <= pad_id < len(tokens) else None,
        chat_template=chat_template,
        clean_up_tokenization_spaces=bool(reader.meta.get("tokenizer.ggml.clean_spaces", False)),
    )
    return fast_tok


def resolve_loyal_gguf_path(path_or_repo: str | Path) -> Path:
    """Resolve a local `.gguf` file, directory containing `.gguf`, or HF repo ID (e.g. `LoyalAI/loyal-6gb`)."""
    p = Path(str(path_or_repo)).expanduser()
    if p.is_file() and p.suffix.lower() == ".gguf":
        return p.resolve()
    if p.is_dir():
        ggufs = sorted(p.glob("*.gguf"))
        if ggufs:
            return ggufs[0].resolve()
        raise FileNotFoundError(f"No .gguf file found in directory: {p}")

    from huggingface_hub import snapshot_download

    snap = Path(
        snapshot_download(
            repo_id=str(path_or_repo),
            allow_patterns=["*.gguf", "README.md", "LICENSE", "SHA256SUMS"],
        )
    )
    ggufs = sorted(snap.glob("*.gguf"))
    if not ggufs:
        raise FileNotFoundError(f"No .gguf file found in HF repo {path_or_repo} ({snap})")
    return ggufs[0].resolve()


def is_loyal_gguf_source(path_or_repo: str | Path) -> bool:
    """Fast heuristic check whether a path or repo ID targets a Loyal GGUF checkpoint."""
    s = str(path_or_repo).strip()
    if s.lower().endswith(".gguf"):
        return True
    p = Path(s).expanduser()
    if p.is_dir() and any(p.glob("*.gguf")):
        return True
    if "loyal-6gb" in s.lower() or s.lower().startswith("loyalai/"):
        return True
    return False
