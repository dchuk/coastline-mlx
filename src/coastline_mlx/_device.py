"""Apple Silicon GPU family detection and strict opt-flag parsing."""

from __future__ import annotations

import functools
import os

import mlx.core as mx

_TRUTHY = frozenset({"1", "true", "yes", "on"})
_FALSY = frozenset({"0", "false", "no", "off"})


@functools.lru_cache(maxsize=1)
def is_apple_g13_gpu() -> bool:
    """Return True on Apple M1-family (`applegpu_g13*`) GPUs."""
    try:
        arch = str(mx.device_info().get("architecture", "")).lower()
        return arch.startswith("applegpu_g13")
    except Exception:
        return False


def resolve_g13_bool_flag(
    env_name: str,
    *,
    default_on_g13: bool = True,
    detector=None,
) -> bool:
    """Resolve an optimization env toggle (`auto`/unset, `1`/`0`, `true`/`false`, `on`/`off`, `yes`/`no`)."""
    det = is_apple_g13_gpu if detector is None else detector
    raw = os.environ.get(env_name)
    if raw is None:
        return bool(default_on_g13 and det())
    norm = raw.strip().lower()
    if norm in ("", "auto"):
        return bool(default_on_g13 and det())
    if norm in _TRUTHY:
        return True
    if norm in _FALSY:
        return False
    raise ValueError(
        f"Invalid {env_name}={raw!r}; expected auto, 1/0, true/false, yes/no, or on/off."
    )


__all__ = ["is_apple_g13_gpu", "resolve_g13_bool_flag"]
