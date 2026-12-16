"""Hugging Face Hub & local checkpoint resolution for Coastline MLX."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional, Set, Tuple, Union

from coastline_mlx.inkling2 import (
    CoastlineInkling2Drafter,
    CoastlineInkling2Model,
    load_coastline_inkling2,
    load_coastline_inkling2_drafter,
    resolve_inkling2_weight_path,
)
from coastline_mlx.loyal import (
    DEFAULT_LOYAL_MODEL_ID,
    LoyalQwen38Model,
    is_loyal_gguf_source,
    load_loyal_gguf,
)
from coastline_mlx.model import (
    CoastlineQwen38Model,
    _resolve_safetensors_path,
    load_coastline_27b_mlx,
)
from coastline_mlx.mtp import CoastlineMTPDrafter, load_coastline_mtp
from coastline_mlx.qwen4 import (
    DFLASH_DEFAULT_REPO_ID,
    CoastlineQwen4DFlashDrafter,
    CoastlineQwen4Model,
    get_host_memory_gib,
    load_coastline_qwen4,
    load_qwen4_dflash,
    resolve_qwen4_weight_paths,
)

DEFAULT_MODEL_ID: str = "inductiveML/Coastline-Qwen3.8-27B-1.77bit"
DEFAULT_QWEN4_MODEL_ID: str = "inductiveML/Coastline-Qwen4-35B-A3B-2.41bit"
DEFAULT_QWEN4_DFLASH_ID: str = DFLASH_DEFAULT_REPO_ID
DEFAULT_INKLING2_MODEL_ID: str = "inductiveML/Coastline-Inkling-2-Mini-1.69bit"
DEFAULT_MTP_MODEL_ID: str = "mlx-community/Qwen3.8-27B-MTP-4bit"


def resolve_model_dir(model_path_or_id: str | Path) -> Path:
    """Resolve a local model folder or download a Hugging Face repo snapshot."""
    candidate = Path(model_path_or_id).expanduser()
    if candidate.is_dir():
        return candidate.resolve()

    from huggingface_hub import snapshot_download

    local_dir = snapshot_download(
        repo_id=str(model_path_or_id),
        allow_patterns=[
            "*.safetensors",
            "*.json",
            "*.txt",
            "*.jinja",
            "LICENSE",
            "NOTICE",
        ],
    )
    return Path(local_dir).resolve()


def detect_model_arch(model_dir: str | Path) -> str:
    """Detect model architecture (`inkling2_loop`, `qwen4_moe`, or `qwen38`) from `config.json`."""
    cfg_path = Path(model_dir) / "config.json"
    if not cfg_path.is_file():
        return "qwen38"
    data = json.loads(cfg_path.read_text(encoding="utf-8"))
    model_type = str(data.get("model_type", "")).lower()
    text_type = str(data.get("text_config", {}).get("model_type", "")).lower()
    archs = " ".join(str(a) for a in data.get("architectures", [])).lower()
    if "inkling2" in model_type or "inkling2" in text_type or "inkling2" in archs:
        return "inkling2_loop"
    if "qwen4" in model_type or "qwen4" in text_type or "qwen4" in archs:
        return "qwen4_moe"
    return "qwen38"


def resolve_weights_path(
    model_dir: str | Path,
    safetensors_path: Optional[str | Path] = None,
) -> Path:
    """Auto-detect decoder `.safetensors` inside `model_dir`."""
    mdir = Path(model_dir)
    arch = detect_model_arch(mdir)
    if arch == "inkling2_loop":
        return resolve_inkling2_weight_path(mdir, safetensors_path=safetensors_path)
    if arch == "qwen4_moe":
        dec_path, _ = resolve_qwen4_weight_paths(mdir, safetensors_path=safetensors_path)
        return dec_path
    return _resolve_safetensors_path(mdir, safetensors_path)


def _find_inkling2_speculator_path(
    model_dir: Path,
    override: Optional[str | Path] = None,
) -> Optional[Path]:
    if override is not None:
        p = Path(override).expanduser()
        if p.exists():
            return p
        return resolve_model_dir(override)
    cands = [
        f for f in sorted(model_dir.glob("*.safetensors"))
        if any(k in f.name.lower() for k in ("speculator", "dspark", "mtp"))
    ]
    return cands[0] if cands else None


def _find_qwen4_dflash_source(
    model_dir: Path,
    *,
    override: Optional[str | Path] = None,
    allow_download: bool = False,
) -> Optional[str | Path]:
    """Resolve Qwen4 DFlash2 source (local first, with optional HF download).

    Order:
      1. Explicit `--dflash-dir` override (local directory or HF repo ID).
      2. Bundled `dflash/` subdir inside `model_dir` (if config.json + *.safetensors present).
      3. Already-cached local Hugging Face snapshot of `DEFAULT_QWEN4_DFLASH_ID` (zero network).
      4. If `allow_download=True` (`--speculative on`, or `--speculative auto` on >=20 GiB Macs),
         return `DEFAULT_QWEN4_DFLASH_ID` to fetch from Hugging Face.
    """
    if override is not None:
        return override
    bundled = model_dir / "dflash"
    if bundled.is_dir() and (bundled / "config.json").is_file() and any(bundled.glob("*.safetensors")):
        return bundled.absolute()
    try:
        from huggingface_hub import snapshot_download  # type: ignore

        cached = snapshot_download(
            repo_id=DEFAULT_QWEN4_DFLASH_ID,
            local_files_only=True,
            allow_patterns=["*.safetensors", "*.json"],
        )
        p = Path(cached).absolute()
        if p.is_dir() and (p / "config.json").is_file() and any(p.glob("*.safetensors")):
            return p
    except Exception:
        pass
    return DEFAULT_QWEN4_DFLASH_ID if allow_download else None


def load_eos_token_ids(
    model_dir: Path,
    tokenizer: Any,
    model: Union[CoastlineQwen38Model, CoastlineQwen4Model, CoastlineInkling2Model, LoyalQwen38Model],
) -> Set[int]:
    """Collect all EOS / stop token IDs from generation_config, config, and tokenizer."""
    eos: Set[int] = set()
    gen_cfg = model_dir / "generation_config.json"
    if gen_cfg.is_file():
        data = json.loads(gen_cfg.read_text(encoding="utf-8"))
        raw_eos = data.get("eos_token_id")
        if isinstance(raw_eos, int):
            eos.add(raw_eos)
        elif isinstance(raw_eos, list):
            eos.update(int(x) for x in raw_eos)

    cfg_eos = getattr(model.config, "eos_token_id", None)
    if isinstance(cfg_eos, int):
        eos.add(cfg_eos)
    elif isinstance(cfg_eos, list):
        eos.update(int(x) for x in cfg_eos)

    tok_eos = getattr(tokenizer, "eos_token_id", None)
    if isinstance(tok_eos, int):
        eos.add(tok_eos)
    # Also include standard chat-template stop tokens if present in vocab
    for tok_str in ("<|im_end|>", "<|endoftext|>", "<|content_model_end_sampling|>"):
        if hasattr(tokenizer, "convert_tokens_to_ids"):
            tid = tokenizer.convert_tokens_to_ids(tok_str)
            if isinstance(tid, int) and tid >= 0:
                eos.add(tid)
    return eos


def load_model_and_tokenizer(
    model_path_or_id: str | Path,
    *,
    safetensors_path: Optional[str | Path] = None,
    use_mtp: bool = True,
    speculative: str = "auto",
    mtp_model: Optional[str | Path] = None,
    dflash_dir: Optional[str | Path] = None,
    dflash_q8: bool = True,
    repack_mode: str = "soa",
    use_dual_gemv: bool = True,
    engram_mode: str = "auto",
    kv_quant: str = "auto",
    use_megakernel: bool = True,
    verbose: bool = True,
) -> Tuple[
    Union[CoastlineQwen38Model, CoastlineQwen4Model, CoastlineInkling2Model, LoyalQwen38Model],
    Optional[Union[CoastlineMTPDrafter, CoastlineInkling2Drafter, CoastlineQwen4DFlashDrafter]],
    Any,
    Set[int],
    Dict[str, Any],
    Path,
]:
    """Auto-detect architecture and load model, optional speculator/MTP/DFlash2 drafter, and tokenizer."""
    from transformers import AutoTokenizer

    spec_mode = "off" if (not use_mtp or str(speculative).lower() == "off") else str(speculative).lower()

    if is_loyal_gguf_source(model_path_or_id):
        model, tokenizer = load_loyal_gguf(
            model_path_or_id,
            weight_mode="auto",
            kv_quant=kv_quant,
            verbose=verbose,
        )
        gguf_dir = Path(getattr(model, "gguf_path", Path("."))).parent
        drafter: Optional[Union[CoastlineMTPDrafter, CoastlineInkling2Drafter, CoastlineQwen4DFlashDrafter]] = None
        if spec_mode != "off":
            mtp_src = mtp_model if mtp_model is not None else DEFAULT_MTP_MODEL_ID
            is_implicit_auto = (mtp_model is None) and (spec_mode == "auto")
            try:
                drafter = load_coastline_mtp(mtp_src, verbose=verbose)
            except Exception as exc:
                if not is_implicit_auto:
                    raise
                if verbose:
                    print(
                        f"[Coastline MTP] Auto-load skipped for Loyal GGUF ({exc}); "
                        "falling back to standalone decode."
                    )
        eos_ids = load_eos_token_ids(gguf_dir, tokenizer, model)
        manifest = {
            "arch": "loyal_qwen35_tq1",
            "weight_mode": model.weight_mode,
            "kv_quant": model.kv_quant,
            "weights_bytes": int(getattr(model, "weights_bytes", 6_152_700_000)),
            "gguf_path": str(getattr(model, "gguf_path", "")),
        }
        return model, drafter, tokenizer, eos_ids, manifest, gguf_dir

    model_dir = resolve_model_dir(model_path_or_id)
    arch = detect_model_arch(model_dir)

    drafter: Optional[Union[CoastlineMTPDrafter, CoastlineInkling2Drafter, CoastlineQwen4DFlashDrafter]] = None
    if arch == "inkling2_loop":
        model, manifest = load_coastline_inkling2(
            model_dir,
            safetensors_path=safetensors_path,
            kv_quant=kv_quant,
            verbose=verbose,
        )
        if spec_mode != "off":
            sp = _find_inkling2_speculator_path(model_dir, override=mtp_model)
            if sp is not None:
                drafter = load_coastline_inkling2_drafter(sp, target=model, verbose=verbose)
            elif spec_mode == "on":
                raise FileNotFoundError(
                    f"Speculative decoding requested (--speculative on) but no 4-bit speculator "
                    f"weight file was found in {model_dir}"
                )
    elif arch == "qwen4_moe":
        model, manifest = load_coastline_qwen4(
            model_dir,
            safetensors_path=safetensors_path,
            engram_mode=engram_mode,
            kv_quant=kv_quant,
            use_megakernel=use_megakernel,
            verbose=verbose,
        )
        if spec_mode != "off":
            # Auto-download DFlash2 on >=20 GiB Macs in `auto` mode (16/18 GiB Macs keep strict
            # <11 GB RAM budget unless bundled/cached or explicitly opted in via --speculative on / --dflash-dir).
            allow_auto_dl = (spec_mode == "on") or (get_host_memory_gib() >= 20.0)
            df_src = _find_qwen4_dflash_source(
                model_dir,
                override=dflash_dir,
                allow_download=allow_auto_dl,
            )
            if df_src is not None:
                is_implicit_auto = (dflash_dir is None) and (spec_mode == "auto")
                try:
                    drafter = load_qwen4_dflash(df_src, quantize_q8=dflash_q8, verbose=verbose)
                except Exception as exc:
                    if not is_implicit_auto:
                        raise
                    if verbose:
                        print(
                            f"[Coastline DFlash2] Auto-load skipped ({exc}); "
                            "falling back to standalone decode."
                        )
    else:
        weights_path = resolve_weights_path(model_dir, safetensors_path)
        model, manifest = load_coastline_27b_mlx(
            model_dir,
            safetensors_path=weights_path,
            repack_mode=repack_mode,
            use_dual_gemv=use_dual_gemv,
            verbose=verbose,
        )
        if spec_mode != "off":
            mtp_src = mtp_model if mtp_model is not None else DEFAULT_MTP_MODEL_ID
            drafter = load_coastline_mtp(mtp_src, verbose=verbose)

    tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
    eos_ids = load_eos_token_ids(model_dir, tokenizer, model)
    return model, drafter, tokenizer, eos_ids, manifest, model_dir


def load(
    model_path_or_id: str | Path,
    *,
    engram_mode: str = "auto",
    kv_quant: str = "auto",
    use_mtp: bool = True,
    speculative: str = "auto",
    mtp_model: Optional[str | Path] = None,
    dflash_dir: Optional[str | Path] = None,
    dflash_q8: bool = True,
    verbose: bool = True,
) -> Tuple[Union[CoastlineQwen38Model, CoastlineQwen4Model, CoastlineInkling2Model, LoyalQwen38Model], Any]:
    """Convenience API: `model, tokenizer = coastline_mlx.load(repo_or_path)`."""
    model, _, tokenizer, _, _, _ = load_model_and_tokenizer(
        model_path_or_id,
        use_mtp=use_mtp,
        speculative=speculative,
        mtp_model=mtp_model,
        dflash_dir=dflash_dir,
        dflash_q8=dflash_q8,
        engram_mode=engram_mode,
        kv_quant=kv_quant,
        verbose=verbose,
    )
    return model, tokenizer


__all__ = [
    "DEFAULT_MODEL_ID",
    "DEFAULT_QWEN4_MODEL_ID",
    "DEFAULT_INKLING2_MODEL_ID",
    "DEFAULT_LOYAL_MODEL_ID",
    "DEFAULT_MTP_MODEL_ID",
    "detect_model_arch",
    "resolve_model_dir",
    "resolve_weights_path",
    "load_eos_token_ids",
    "load_model_and_tokenizer",
    "load",
]
