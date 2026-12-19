"""Jetsam-aware memory containment, tiered active reclaim, and MLX Metal limit tuning.

Ported from `oxil` v0.1.8/v0.1.9 (`memory.rs`, `reclaim.rs`, `hypic_ops.rs`, and `bridge.cpp`):
  - `read_darwin_vm_pressure_level`: reads Darwin `kern.memorystatus_vm_pressure_level`
    via `ctypes` `sysctlbyname` (`1`=normal, `2`=warn, `4`=critical).
  - `MemoryBudget`: computes macOS Jetsam-safe process memory ceilings (`RAM - 7 GiB` on
    `<= 28 GiB` Macs, `RAM - clamp(0.15 * RAM, 6 GiB, 16 GiB)` on `> 28 GiB`, floor `8 GiB`,
    overridable via `COASTLINE_MEMORY_CEILING_GB`) with Soft (`85%`), Hard (`95%`), and
    85% Metal working-set `effective_soft_ceiling_bytes` watermarks.
  - `current_footprint_bytes`: `max(mx.get_active_memory(), phys_footprint)` using
    Darwin Mach `task_vm_info.phys_footprint`.
  - `MemoryPressureManager`: tracks `soft_threshold`, `hard_threshold`, `reclaim_pending`,
    Darwin VM pressure escalation, `evaluate_footprint_only()` Yellow-hysteresis guard, and
    runs an ascending-disruption 5-stage reclaim ladder stopping as soon as
    `used + headroom < soft`:
      0. Drain completed SSD writes + `mx.clear_cache()` (0 loss)
      1. Clear auxiliary CPU/token caches + `gc.collect()` + `mx.clear_cache()` (0 KV loss)
      2. `hot_pool.trim_checkpoints_all()` (keeps all live trailing sessions intact)
      3. `hot_pool.evict_lru_keeping_mru()` (keeps the MRU active conversation intact)
      4. (`hard=True` only, still `Hard`) `hot_pool.evict_all()` + `mx.clear_cache()`
  - `check_mid_prefill_pressure` & `MidPrefillMemoryPressureError`: mid-prefill pressure
    reclamation and clean abort on persistent `Hard` saturation.
  - `resolve_prefill_step_tokens`: working-set-aware prefill micro-step token sizing.
  - `configure_mlx_memory_limits`: bounds `mx.set_cache_limit(...)` by Apple Metal
    `max_recommended_working_set_size` (or host RAM) across all model families (`128 MiB` on
    `<= 20 GiB` compact Macs, preserving Inkling2's `2 GiB`).
  - `configure_mlx_cb_env`: tunes `MLX_MAX_MB_PER_BUFFER` (`512` on compact `<= 20 GiB` ws /
    `<= 28 GiB` RAM Macs, `4096` on roomy Macs; without raising `MLX_MAX_OPS_PER_BUFFER`)
    and `MLX_METAL_FAST_SYNCH="1"` prior to MLX init.

IMPORTANT: This module intentionally avoids importing `mlx.core` at module import time
so callers can invoke `configure_mlx_cb_env()` strictly before MLX initializes Metal.
"""

from __future__ import annotations

import ctypes
import gc
import os
import sys
import threading
from dataclasses import dataclass
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Tuple

MIB: int = 1024 * 1024
GIB: int = 1024 * 1024 * 1024

DEFAULT_SOFT_THRESHOLD: float = 0.85
DEFAULT_HARD_THRESHOLD: float = 0.95
DEFAULT_RETRY_AFTER_SECS: int = 2

_FALSY_ENV = frozenset({"0", "false", "no", "off"})
_UNLIMITED_ENV = frozenset({"0", "off", "none", "unlimited"})


class MemoryPressureLevel(str, Enum):
    """Observed process memory pressure relative to the configured Jetsam ceiling."""

    OK = "ok"
    SOFT = "soft"
    HARD = "hard"


class MemoryPressureError(RuntimeError):
    """Raised when incoming inference work must be rejected under Hard memory pressure."""

    def __init__(
        self,
        message: str = "Server memory pressure exceeded hard ceiling; retry shortly.",
        *,
        observed_bytes: int = 0,
        ceiling_bytes: int = 0,
        retry_after_secs: int = DEFAULT_RETRY_AFTER_SECS,
    ) -> None:
        super().__init__(message)
        self.observed_bytes = max(0, int(observed_bytes))
        self.ceiling_bytes = max(0, int(ceiling_bytes))
        self.retry_after_secs = max(1, int(retry_after_secs))


class MidPrefillMemoryPressureError(MemoryPressureError):
    """Raised when Hard memory pressure persists mid-prefill even after active reclamation."""

    def __init__(
        self,
        message: str = "Mid-prefill memory pressure exceeded hard ceiling; aborting prefill.",
        *,
        level: MemoryPressureLevel = MemoryPressureLevel.HARD,
        footprint_bytes: int = 0,
        ceiling_bytes: int = 0,
        retry_after_secs: int = DEFAULT_RETRY_AFTER_SECS,
    ) -> None:
        fp = max(0, int(footprint_bytes))
        super().__init__(
            message,
            observed_bytes=fp,
            ceiling_bytes=ceiling_bytes,
            retry_after_secs=retry_after_secs,
        )
        self.level = level
        self.footprint_bytes = fp


def read_darwin_vm_pressure_level() -> int:
    """Read Darwin kernel `kern.memorystatus_vm_pressure_level` via `sysctlbyname`.

    Returns `1` (normal), `2` (warn / Yellow), or `4` (critical / Red).
    Safely falls back to `1` on non-Darwin platforms or on sysctl error.
    """
    if sys.platform != "darwin":
        return 1
    try:
        libc = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
        sysctlbyname = libc.sysctlbyname
        sysctlbyname.argtypes = [
            ctypes.c_char_p,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_size_t),
            ctypes.c_void_p,
            ctypes.c_size_t,
        ]
        sysctlbyname.restype = ctypes.c_int
        level = ctypes.c_int(1)
        size = ctypes.c_size_t(ctypes.sizeof(level))
        rc = sysctlbyname(
            b"kern.memorystatus_vm_pressure_level",
            ctypes.byref(level),
            ctypes.byref(size),
            None,
            0,
        )
        if rc == 0 and size.value == ctypes.sizeof(level) and level.value > 0:
            return int(level.value)
    except Exception:
        pass
    return 1


def physical_memory_bytes() -> int:
    """Return total host physical RAM in bytes (`0` if unavailable)."""
    try:
        page_size = int(os.sysconf("SC_PAGE_SIZE"))
        phys_pages = int(os.sysconf("SC_PHYS_PAGES"))
        if page_size > 0 and phys_pages > 0:
            return page_size * phys_pages
    except Exception:
        pass
    return 0


def default_memory_ceiling_bytes(physical_bytes: Optional[int] = None) -> int:
    """Compute macOS Jetsam-safe default ceiling (`RAM - 7 GiB` on `<= 28 GiB`, else `RAM - clamp(0.15 * RAM, 6 GiB, 16 GiB)`, floor `8 GiB`)."""
    phys = physical_memory_bytes() if physical_bytes is None else int(physical_bytes)
    if phys <= 0:
        return 56 * GIB
    if phys <= 28 * GIB:
        return max(8 * GIB, max(0, phys - 7 * GIB))
    reserve_15_pct = (phys * 15) // 100
    os_reserve = max(6 * GIB, min(16 * GIB, reserve_15_pct))
    return max(8 * GIB, max(0, phys - os_reserve))


def resolve_memory_ceiling_bytes(
    physical_bytes: Optional[int] = None,
    explicit_ceiling_gb: Optional[float] = None,
) -> int:
    """Resolve effective process memory ceiling honoring explicit override and `COASTLINE_MEMORY_CEILING_GB`."""
    if explicit_ceiling_gb is not None:
        val = float(explicit_ceiling_gb)
        return int(val * GIB) if val > 0.0 else 0

    raw = os.environ.get("COASTLINE_MEMORY_CEILING_GB")
    if raw is not None and raw.strip():
        norm = raw.strip().lower()
        if norm in _UNLIMITED_ENV:
            return 0
        try:
            val = float(norm)
            return int(val * GIB) if val > 0.0 else 0
        except ValueError:
            pass

    return default_memory_ceiling_bytes(physical_bytes)


@dataclass(frozen=True)
class MemoryBudget:
    """Process memory budget with Soft (`85%`), Hard (`95%`), and 85% Metal working-set watermarks."""

    ceiling_bytes: int
    soft_threshold: float = DEFAULT_SOFT_THRESHOLD
    hard_threshold: float = DEFAULT_HARD_THRESHOLD
    retry_after_secs: int = DEFAULT_RETRY_AFTER_SECS
    working_set_bytes: int = 0
    base_gpu_bytes: int = 0

    @classmethod
    def for_host(
        cls,
        physical_bytes: Optional[int] = None,
        *,
        ram_gib: Optional[float] = None,
        ceiling_gb: Optional[float] = None,
        soft_threshold: float = DEFAULT_SOFT_THRESHOLD,
        hard_threshold: float = DEFAULT_HARD_THRESHOLD,
        retry_after_secs: int = DEFAULT_RETRY_AFTER_SECS,
        working_set_bytes: Optional[int] = None,
        base_gpu_bytes: int = 0,
    ) -> "MemoryBudget":
        """Build a host-scaled `MemoryBudget` honoring `COASTLINE_MEMORY_CEILING_GB` and Metal working set."""
        eff_phys = physical_bytes
        if eff_phys is None and ram_gib is not None:
            eff_phys = int(float(ram_gib) * GIB)
        ceiling = resolve_memory_ceiling_bytes(
            physical_bytes=eff_phys,
            explicit_ceiling_gb=ceiling_gb,
        )
        if working_set_bytes is not None:
            eff_ws = max(0, int(working_set_bytes))
        elif eff_phys is None and ceiling_gb is None:
            eff_ws = get_metal_working_set_bytes()
        else:
            eff_ws = 0
        return cls(
            ceiling_bytes=ceiling,
            soft_threshold=float(soft_threshold),
            hard_threshold=float(hard_threshold),
            retry_after_secs=max(1, int(retry_after_secs)),
            working_set_bytes=eff_ws,
            base_gpu_bytes=max(0, int(base_gpu_bytes)),
        )

    @classmethod
    def for_host_memory(
        cls,
        physical_bytes: Optional[int] = None,
        *,
        ram_gib: Optional[float] = None,
        ceiling_gb: Optional[float] = None,
        soft_threshold: float = DEFAULT_SOFT_THRESHOLD,
        hard_threshold: float = DEFAULT_HARD_THRESHOLD,
        retry_after_secs: int = DEFAULT_RETRY_AFTER_SECS,
        working_set_bytes: Optional[int] = None,
        base_gpu_bytes: int = 0,
    ) -> "MemoryBudget":
        """Build a host-scaled `MemoryBudget` (alias for `for_host`, matching `HotSessionPool.for_host_memory`)."""
        return cls.for_host(
            physical_bytes=physical_bytes,
            ram_gib=ram_gib,
            ceiling_gb=ceiling_gb,
            soft_threshold=soft_threshold,
            hard_threshold=hard_threshold,
            retry_after_secs=retry_after_secs,
            working_set_bytes=working_set_bytes,
            base_gpu_bytes=base_gpu_bytes,
        )

    @property
    def ceiling_gb(self) -> float:
        return float(self.ceiling_bytes) / float(GIB)

    @property
    def soft_bytes(self) -> int:
        if self.ceiling_bytes <= 0:
            return 0
        return int(float(self.ceiling_bytes) * float(self.soft_threshold))

    @property
    def effective_soft_ceiling_bytes(self) -> int:
        """Effective soft watermark capped by 85% of Metal working set when `working_set_bytes >= 16 GiB`."""
        if self.ceiling_bytes <= 0:
            return 0
        guard_soft = self.soft_bytes
        ws = int(self.working_set_bytes)
        if ws >= 16 * GIB:
            residency_soft = int(0.85 * ws)
            base_floor = max(0, int(self.base_gpu_bytes)) + 2 * GIB
            return min(guard_soft, max(residency_soft, base_floor))
        return guard_soft

    @property
    def hard_bytes(self) -> int:
        if self.ceiling_bytes <= 0:
            return 0
        return int(float(self.ceiling_bytes) * float(self.hard_threshold))

    def evaluate(
        self,
        gpu_active_bytes: int,
        phys_footprint_bytes: int = 0,
        *,
        headroom_bytes: int = 0,
        vm_pressure_level: int = 1,
    ) -> MemoryPressureLevel:
        """Evaluate pressure using `max(gpu_active, phys_footprint) + headroom_bytes`,
        85% working-set soft cap, and Darwin kernel VM pressure (`1`=normal, `2`=warn, `4`=critical)."""
        if self.ceiling_bytes <= 0:
            return MemoryPressureLevel.OK
        headroom = max(0, int(headroom_bytes))
        observed = max(0, int(gpu_active_bytes), int(phys_footprint_bytes)) + headroom
        ratio = float(observed) / float(self.ceiling_bytes)
        if ratio >= self.hard_threshold:
            base = MemoryPressureLevel.HARD
        elif ratio >= self.soft_threshold:
            base = MemoryPressureLevel.SOFT
        else:
            eff_soft = self.effective_soft_ceiling_bytes
            if eff_soft > 0 and eff_soft < self.soft_bytes and observed >= eff_soft:
                base = MemoryPressureLevel.SOFT
            else:
                base = MemoryPressureLevel.OK

        vm = int(vm_pressure_level)
        if vm >= 4 and ratio >= 0.75:
            return MemoryPressureLevel.HARD
        if vm >= 2 and ratio >= 0.70 and base == MemoryPressureLevel.OK:
            return MemoryPressureLevel.SOFT
        return base

    def evaluate_footprint_only(
        self,
        gpu_active_bytes: int,
        phys_footprint_bytes: int = 0,
        *,
        headroom_bytes: int = 0,
    ) -> MemoryPressureLevel:
        """Evaluate pressure strictly against byte/working-set watermarks (ignoring OS VM pressure)."""
        return self.evaluate(
            gpu_active_bytes,
            phys_footprint_bytes,
            headroom_bytes=headroom_bytes,
            vm_pressure_level=1,
        )


def _get_mx() -> Any:
    import mlx.core as mx

    return mx


def get_process_phys_footprint_bytes() -> int:
    """Read live Darwin process `phys_footprint` in bytes (reusing `warm_cache`'s Mach ctypes reader)."""
    try:
        from coastline_mlx.warm_cache import get_process_phys_footprint_bytes as _wc_phys

        return max(0, int(_wc_phys()))
    except Exception:
        try:
            from coastline_mlx.warm_cache import get_macos_memory_stats

            stats = get_macos_memory_stats()
            return max(0, int(stats.get("phys_footprint_bytes", 0)))
        except Exception:
            return 0


def current_gpu_active_bytes() -> int:
    """Return active MLX Metal memory in bytes (`0` if unavailable)."""
    try:
        mx = _get_mx()
        if hasattr(mx, "get_active_memory"):
            return max(0, int(mx.get_active_memory()))
    except Exception:
        pass
    return 0


def current_footprint_bytes() -> int:
    """Return `max(mx.get_active_memory(), get_process_phys_footprint_bytes())`."""
    return max(current_gpu_active_bytes(), get_process_phys_footprint_bytes())


def _default_clear_mlx_cache() -> None:
    try:
        mx = _get_mx()
        if hasattr(mx, "clear_cache"):
            mx.clear_cache()
    except Exception:
        pass


def get_metal_working_set_bytes() -> int:
    """Query Apple Metal `max_recommended_working_set_size` in bytes (`0` if unavailable)."""
    try:
        mx = _get_mx()
        info: Any = None
        if hasattr(mx, "device_info"):
            info = mx.device_info()
        elif hasattr(mx, "metal") and hasattr(mx.metal, "device_info"):
            info = mx.metal.device_info()
        if isinstance(info, dict):
            ws = info.get("max_recommended_working_set_size")
            if isinstance(ws, (int, float)) and ws > 0:
                return int(ws)
    except Exception:
        pass
    return 0


def configure_mlx_cb_env(
    *,
    working_set_bytes: Optional[int] = None,
) -> Dict[str, str]:
    """Tune MLX Metal command-buffer env vars before MLX init when `COASTLINE_MLX_CB_TUNE != '0'`.

    Sets `MLX_MAX_MB_PER_BUFFER="512"` on compact Macs (`working_set_bytes <= 20 GiB`, or host
    RAM `<= 28 GiB` when called pre-MLX-init) and `"4096"` on roomy Macs (WITHOUT raising
    `MLX_MAX_OPS_PER_BUFFER`, which regresses Qwen4/Loyal decode!), plus `MLX_METAL_FAST_SYNCH="1"`
    via `os.environ.setdefault` so explicit user overrides always win.
    """
    raw_toggle = os.environ.get("COASTLINE_MLX_CB_TUNE", "1").strip().lower()
    if raw_toggle in _FALSY_ENV:
        return {}
    if working_set_bytes is not None:
        ws = int(working_set_bytes)
        is_compact = ws > 0 and ws <= 20 * GIB
    else:
        phys = physical_memory_bytes()
        is_compact = phys > 0 and phys <= 28 * GIB
    mb_default = "512" if is_compact else "4096"
    os.environ.setdefault("MLX_MAX_MB_PER_BUFFER", mb_default)
    os.environ.setdefault("MLX_METAL_FAST_SYNCH", "1")
    return {
        "MLX_MAX_MB_PER_BUFFER": os.environ["MLX_MAX_MB_PER_BUFFER"],
        "MLX_METAL_FAST_SYNCH": os.environ["MLX_METAL_FAST_SYNCH"],
    }


def resolve_mlx_cache_limit_bytes(
    explicit_cache_gb: Optional[float] = None,
    *,
    model_family: Optional[str] = None,
    working_set_bytes: Optional[int] = None,
) -> Optional[int]:
    """Compute MLX allocator cache limit in bytes (`None` only when explicitly disabled).

    Scaling by Apple Metal `max_recommended_working_set_size` (falling back to host RAM):
      - `<= 20 GiB` -> `128 MiB` (compact 16-24 GB Macs)
      - `<= 24 GiB` -> `256 MiB`
      - `<= 40 GiB` -> `512 MiB`
      - `>  40 GiB` -> `1 GiB`
    Respects explicit `explicit_cache_gb` (`--max-cache-gb`) and `COASTLINE_MAX_CACHE_GB`,
    and preserves Inkling-2-Mini's existing `2.0 GiB` default when `model_family == "inkling2"`.
    """
    if explicit_cache_gb is not None:
        val = float(explicit_cache_gb)
        return int(val * GIB) if val > 0.0 else None

    raw = os.environ.get("COASTLINE_MAX_CACHE_GB")
    if raw is not None and raw.strip():
        norm = raw.strip().lower()
        if norm in _UNLIMITED_ENV:
            return None
        val = float(norm)
        return int(val * GIB) if val > 0.0 else None

    fam = (model_family or "").strip().lower()
    if fam == "inkling2":
        return int(2.0 * GIB)

    ws = (
        int(working_set_bytes)
        if working_set_bytes is not None
        else (get_metal_working_set_bytes() or physical_memory_bytes())
    )
    if ws > 0 and ws <= 20 * GIB:
        return 128 * MIB
    if ws > 0 and ws <= 24 * GIB:
        return 256 * MIB
    if ws > 0 and ws <= 40 * GIB:
        return 512 * MIB
    return 1024 * MIB


def configure_mlx_memory_limits(
    explicit_cache_gb: Optional[float] = None,
    *,
    model_family: Optional[str] = None,
    working_set_bytes: Optional[int] = None,
) -> Optional[int]:
    """Apply `mx.set_cache_limit(...)` scaled by Metal working set / host RAM across all model families."""
    eff_ws = (
        int(working_set_bytes)
        if working_set_bytes is not None
        else (get_metal_working_set_bytes() or physical_memory_bytes())
    )
    if eff_ws > 0 and eff_ws <= 20 * GIB:
        raw_toggle = os.environ.get("COASTLINE_MLX_CB_TUNE", "1").strip().lower()
        if raw_toggle not in _FALSY_ENV:
            os.environ.setdefault("MLX_MAX_MB_PER_BUFFER", "512")

    limit_bytes = resolve_mlx_cache_limit_bytes(
        explicit_cache_gb,
        model_family=model_family,
        working_set_bytes=eff_ws,
    )
    if limit_bytes is None or limit_bytes <= 0:
        return None
    mx = _get_mx()
    if hasattr(mx, "set_cache_limit"):
        mx.set_cache_limit(limit_bytes)
        return limit_bytes
    return None


def resolve_prefill_step_tokens(
    *,
    is_trellis: bool = True,
    working_set_bytes: Optional[int] = None,
    host_ram_gib: Optional[float] = None,
) -> int:
    """Compute working-set-aware prefill micro-step token budget.

    Precedence:
      1. `COASTLINE_PREFILL_STEP_TOKENS` env override (clamped to `[128, 2048]`).
      2. Metal `working_set_bytes` (falling back to `host_ram_gib * 0.67 * GIB` or host sysconf):
         - `< 20 GiB` ws (16-24 GB Macs): `256` tokens (bounds 40L transient peak to ~0.8 GiB).
         - `20 GiB <= ws < 32 GiB` (32-36 GB Macs, e.g. M1 Pro 32 GB ~21.3 GiB ws):
           `512` when `COASTLINE_LOW_MEM_PREFILL=1`, else `1024`.
         - `ws >= 32 GiB` (48 GB+ Macs) or unavailable (`0`):
           `1024` for trellis (`is_trellis=True`), `2048` for non-trellis (`is_trellis=False`).
    """
    raw = os.environ.get("COASTLINE_PREFILL_STEP_TOKENS")
    if raw is not None and raw.strip():
        try:
            val = int(raw.strip())
            return max(128, min(2048, val))
        except ValueError:
            pass

    ws = 0
    if working_set_bytes is not None and int(working_set_bytes) > 0:
        ws = int(working_set_bytes)
    if host_ram_gib is not None and float(host_ram_gib) > 0.0:
        ram_ws = int(float(host_ram_gib) * 0.67 * GIB)
        ws = min(ws, ram_ws) if ws > 0 else ram_ws
    if working_set_bytes is None and host_ram_gib is None:
        ws = get_metal_working_set_bytes()
        if ws <= 0:
            phys = physical_memory_bytes()
            if phys > 0:
                ws = int(float(phys) * 0.67)

    if ws <= 0 or ws >= 32 * GIB:
        return 1024 if is_trellis else 2048
    if ws < 20 * GIB:
        return 256
    low_mem_raw = os.environ.get("COASTLINE_LOW_MEM_PREFILL", "").strip().lower()
    if low_mem_raw in ("1", "true", "yes", "on"):
        return 512
    return 1024


@dataclass
class ReclaimStats:
    """Summary of resources released by a single `MemoryPressureManager.reclaim()` pass."""

    stage_reached: int = 0
    drained_disk_writes: int = 0
    mlx_cache_cleared: bool = False
    aux_entries_cleared: int = 0
    checkpoints_trimmed: int = 0
    lru_slots_evicted: int = 0
    all_slots_evicted: int = 0
    footprint_before_bytes: int = 0
    footprint_after_bytes: int = 0
    level_before: MemoryPressureLevel = MemoryPressureLevel.OK
    level_after: MemoryPressureLevel = MemoryPressureLevel.OK

    @property
    def freed_anything(self) -> bool:
        return bool(
            self.drained_disk_writes > 0
            or self.aux_entries_cleared > 0
            or self.checkpoints_trimmed > 0
            or self.lru_slots_evicted > 0
            or self.all_slots_evicted > 0
            or self.footprint_after_bytes < self.footprint_before_bytes
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "stage_reached": self.stage_reached,
            "drained_disk_writes": self.drained_disk_writes,
            "mlx_cache_cleared": self.mlx_cache_cleared,
            "aux_entries_cleared": self.aux_entries_cleared,
            "checkpoints_trimmed": self.checkpoints_trimmed,
            "lru_slots_evicted": self.lru_slots_evicted,
            "all_slots_evicted": self.all_slots_evicted,
            "footprint_before_bytes": self.footprint_before_bytes,
            "footprint_after_bytes": self.footprint_after_bytes,
            "level_before": self.level_before.value,
            "level_after": self.level_after.value,
        }


class MemoryPressureManager:
    """Active tiered Soft/Hard memory pressure controller for Coastline inference workers."""

    def __init__(
        self,
        budget: Optional[MemoryBudget] = None,
        *,
        footprint_fn: Optional[Callable[[], int]] = None,
        gpu_active_fn: Optional[Callable[[], int]] = None,
        phys_footprint_fn: Optional[Callable[[], int]] = None,
        clear_cache_fn: Optional[Callable[[], None]] = None,
        vm_pressure_fn: Optional[Callable[[], int]] = None,
    ) -> None:
        self.budget: MemoryBudget = budget if budget is not None else MemoryBudget.for_host()
        self._footprint_fn = footprint_fn
        self._gpu_active_fn = gpu_active_fn
        self._phys_footprint_fn = phys_footprint_fn
        self._clear_cache_fn = clear_cache_fn or _default_clear_mlx_cache
        self._vm_pressure_fn = vm_pressure_fn if vm_pressure_fn is not None else read_darwin_vm_pressure_level

        self._lock = threading.Lock()
        self._reclaim_pending: bool = False
        self.reclaim_runs: int = 0
        self.soft_admissions: int = 0
        self.hard_rejections: int = 0
        self.last_reclaim: Optional[ReclaimStats] = None

    @property
    def soft_threshold(self) -> float:
        return self.budget.soft_threshold

    @property
    def hard_threshold(self) -> float:
        return self.budget.hard_threshold

    @property
    def retry_after_secs(self) -> int:
        return self.budget.retry_after_secs

    @property
    def reclaim_pending(self) -> bool:
        with self._lock:
            return self._reclaim_pending

    @reclaim_pending.setter
    def reclaim_pending(self, value: bool) -> None:
        with self._lock:
            self._reclaim_pending = bool(value)

    def measure(self) -> Tuple[int, int, int]:
        """Return `(gpu_active_bytes, phys_footprint_bytes, observed_bytes)`."""
        if self._footprint_fn is not None:
            obs = max(0, int(self._footprint_fn()))
            gpu = max(0, int(self._gpu_active_fn())) if self._gpu_active_fn is not None else obs
            phys = max(0, int(self._phys_footprint_fn())) if self._phys_footprint_fn is not None else obs
            return gpu, phys, max(obs, gpu, phys)
        gpu = max(0, int(self._gpu_active_fn())) if self._gpu_active_fn is not None else current_gpu_active_bytes()
        phys = (
            max(0, int(self._phys_footprint_fn()))
            if self._phys_footprint_fn is not None
            else get_process_phys_footprint_bytes()
        )
        return gpu, phys, max(gpu, phys)

    def _read_vm_pressure(self) -> int:
        try:
            lvl = int(self._vm_pressure_fn())
            return lvl if lvl > 0 else 1
        except Exception:
            return 1

    def evaluate(self, *, headroom_bytes: int = 0) -> MemoryPressureLevel:
        """Evaluate current pressure level including Darwin kernel VM pressure escalation."""
        gpu, phys, obs = self.measure()
        vm_lvl = self._read_vm_pressure()
        return self.budget.evaluate(
            obs,
            max(gpu, phys),
            headroom_bytes=headroom_bytes,
            vm_pressure_level=vm_lvl,
        )

    def evaluate_footprint_only(self, *, headroom_bytes: int = 0) -> MemoryPressureLevel:
        """Evaluate pressure strictly against byte/working-set watermarks (ignoring OS Yellow hysteresis)."""
        gpu, phys, obs = self.measure()
        return self.budget.evaluate_footprint_only(
            obs,
            max(gpu, phys),
            headroom_bytes=headroom_bytes,
        )

    def _is_below_soft(self, headroom_bytes: int = 0) -> bool:
        return self.evaluate(headroom_bytes=headroom_bytes) == MemoryPressureLevel.OK

    def _is_footprint_below_soft(self, *, hard: bool = False, headroom_bytes: int = 0) -> bool:
        if self.evaluate_footprint_only(headroom_bytes=headroom_bytes) != MemoryPressureLevel.OK:
            return False
        if hard and self.evaluate(headroom_bytes=headroom_bytes) == MemoryPressureLevel.HARD:
            return False
        return True

    def check_admission(
        self,
        *,
        is_busy: bool = False,
        hot_pool: Any = None,
        disk_cache: Any = None,
        token_cache: Any = None,
        headroom_bytes: int = 0,
    ) -> Tuple[bool, MemoryPressureLevel, Optional[ReclaimStats]]:
        """Evaluate request admission under Soft (`85%`) and Hard (`95%`) watermarks.

        - `OK`: admit immediately.
        - `SOFT`: admit request and set `reclaim_pending = True` for post-turn housekeeping.
        - `HARD`: if busy, reject (`False`); if idle, run sync hard reclaim first and admit if
          reclaim drops pressure below Hard, otherwise reject (`False`).
        """
        level = self.evaluate(headroom_bytes=headroom_bytes)
        if level == MemoryPressureLevel.OK:
            return True, level, None

        if level == MemoryPressureLevel.SOFT:
            with self._lock:
                self._reclaim_pending = True
                self.soft_admissions += 1
            return True, level, None

        # Hard pressure (>= 95%)
        if is_busy:
            with self._lock:
                self._reclaim_pending = True
                self.hard_rejections += 1
            return False, level, None

        stats = self.reclaim(
            hot_pool=hot_pool,
            disk_cache=disk_cache,
            token_cache=token_cache,
            hard=True,
            headroom_bytes=headroom_bytes,
        )
        after_level = self.evaluate(headroom_bytes=headroom_bytes)
        if after_level == MemoryPressureLevel.OK:
            return True, after_level, stats
        if after_level == MemoryPressureLevel.SOFT:
            with self._lock:
                self._reclaim_pending = True
                self.soft_admissions += 1
            return True, after_level, stats

        with self._lock:
            self.hard_rejections += 1
        return False, after_level, stats

    def reclaim(
        self,
        *,
        hot_pool: Any = None,
        disk_cache: Any = None,
        token_cache: Any = None,
        hard: bool = False,
        headroom_bytes: int = 0,
        drain_timeout_s: float = 0.5,
    ) -> ReclaimStats:
        """Run the 5-stage ascending-disruption reclaim ladder, stopping as soon as `used + headroom < soft`.

        Stages:
          0. `drain_disk_writes()` + `mx.clear_cache()` (0 loss)
          1. Clear auxiliary CPU/token caches + `gc.collect()` + `mx.clear_cache()` (0 KV loss)
          2. `hot_pool.trim_checkpoints_all()` + `mx.clear_cache()` (keeps live trailing sessions)
          3. `hot_pool.evict_lru_keeping_mru()` + `mx.clear_cache()` (protects active MRU session)
          4. (`hard=True` only, still `Hard`) `hot_pool.evict_all()` + `mx.clear_cache()`
        """
        _, _, before_bytes = self.measure()
        level_before = self.evaluate(headroom_bytes=headroom_bytes)
        stats = ReclaimStats(
            stage_reached=0,
            footprint_before_bytes=before_bytes,
            level_before=level_before,
        )

        def _finish() -> ReclaimStats:
            _, _, after_bytes = self.measure()
            stats.footprint_after_bytes = after_bytes
            stats.level_after = self.evaluate(headroom_bytes=headroom_bytes)
            with self._lock:
                self.reclaim_runs += 1
                self.last_reclaim = stats
            return stats

        # Resolve disk cache from explicit arg or attached HotSessionPool._disk_cache
        eff_disk = disk_cache
        if eff_disk is None and hot_pool is not None:
            eff_disk = getattr(hot_pool, "_disk_cache", None)

        # Stage 0: drain completed/pending SSD writes + flush MLX allocator cache (0 eviction loss).
        stats.stage_reached = 0
        if eff_disk is not None:
            if hasattr(eff_disk, "drain_pending_writes"):
                try:
                    stats.drained_disk_writes = int(eff_disk.drain_pending_writes(timeout_s=drain_timeout_s))
                except Exception:
                    pass
            elif hasattr(eff_disk, "flush"):
                try:
                    eff_disk.flush(timeout=drain_timeout_s)
                except Exception:
                    pass
        self._clear_cache_fn()
        stats.mlx_cache_cleared = True
        if self._is_below_soft(headroom_bytes=headroom_bytes):
            return _finish()

        # Stage 1: release auxiliary CPU/token caches + Python cyclic refs + flush MLX cache (0 KV loss).
        stats.stage_reached = 1
        aux_cleared = 0
        if token_cache is not None and hasattr(token_cache, "clear"):
            try:
                res = token_cache.clear()
                if isinstance(res, int):
                    aux_cleared += res
            except Exception:
                pass
        stats.aux_entries_cleared = aux_cleared
        gc.collect()
        self._clear_cache_fn()
        # Use footprint-only check before entering destructive Stages 2/3/4 so external macOS
        # Yellow hysteresis does not wipe live checkpoints/sessions when our footprint is OK.
        if self._is_footprint_below_soft(hard=hard, headroom_bytes=headroom_bytes):
            return _finish()

        # Stage 2: trim unshared rewind checkpoints across every slot while keeping live sessions intact.
        stats.stage_reached = 2
        if hot_pool is not None and hasattr(hot_pool, "trim_checkpoints_all"):
            trimmed = int(hot_pool.trim_checkpoints_all())
            stats.checkpoints_trimmed = trimmed
            if trimmed > 0:
                gc.collect()
                self._clear_cache_fn()
                if self._is_footprint_below_soft(hard=hard, headroom_bytes=headroom_bytes):
                    return _finish()

        # Stage 3: evict older LRU hot sessions while preserving the MRU active conversation.
        stats.stage_reached = 3
        if hot_pool is not None and hasattr(hot_pool, "evict_lru_keeping_mru"):
            evicted_lru = int(hot_pool.evict_lru_keeping_mru())
            stats.lru_slots_evicted = evicted_lru
            if evicted_lru > 0:
                gc.collect()
                self._clear_cache_fn()
                if self._is_footprint_below_soft(hard=hard, headroom_bytes=headroom_bytes):
                    return _finish()

        # Stage 4: Hard-only last resort — drop all remaining hot sessions if still at Hard pressure.
        if hard and self.evaluate(headroom_bytes=headroom_bytes) == MemoryPressureLevel.HARD:
            stats.stage_reached = 4
            if hot_pool is not None and hasattr(hot_pool, "evict_all"):
                evicted_all = int(hot_pool.evict_all())
                stats.all_slots_evicted = evicted_all
                if evicted_all > 0:
                    gc.collect()
                    self._clear_cache_fn()

        return _finish()

    def post_turn_housekeeping(
        self,
        *,
        hot_pool: Any = None,
        disk_cache: Any = None,
        token_cache: Any = None,
        drain_timeout_s: float = 0.1,
    ) -> Optional[ReclaimStats]:
        """Run end-of-turn cleanup before signaling SSE completion.

        Drains disk writes, flushes the MLX allocator cache, clears `reclaim_pending`, and runs
        tiered reclamation whenever pressure is `Soft` or `Hard` (or `reclaim_pending` was flagged).
        """
        eff_disk = disk_cache
        if eff_disk is None and hot_pool is not None:
            eff_disk = getattr(hot_pool, "_disk_cache", None)
        if eff_disk is not None and hasattr(eff_disk, "drain_pending_writes"):
            try:
                eff_disk.drain_pending_writes(timeout_s=drain_timeout_s)
            except Exception:
                pass
        self._clear_cache_fn()

        with self._lock:
            was_pending = self._reclaim_pending
            self._reclaim_pending = False

        level = self.evaluate()
        if level != MemoryPressureLevel.OK or was_pending:
            return self.reclaim(
                hot_pool=hot_pool,
                disk_cache=eff_disk,
                token_cache=token_cache,
                hard=(level == MemoryPressureLevel.HARD),
                drain_timeout_s=drain_timeout_s,
            )
        return None

    def telemetry(self) -> Dict[str, Any]:
        """Return live memory pressure metrics for `/health` and `/v1/telemetry`."""
        gpu, phys, obs = self.measure()
        vm_lvl = self._read_vm_pressure()
        level = self.budget.evaluate(obs, max(gpu, phys), vm_pressure_level=vm_lvl)
        ceiling = self.budget.ceiling_bytes
        util = round(float(obs) / float(ceiling), 4) if ceiling > 0 else 0.0
        with self._lock:
            pending = self._reclaim_pending
            runs = self.reclaim_runs
            soft_cnt = self.soft_admissions
            hard_cnt = self.hard_rejections
        return {
            "pressure": level.value,
            "vm_pressure_level": vm_lvl,
            "ceiling_bytes": ceiling,
            "ceiling_gb": round(float(ceiling) / float(GIB), 3),
            "effective_soft_ceiling_bytes": self.budget.effective_soft_ceiling_bytes,
            "soft_threshold": self.soft_threshold,
            "hard_threshold": self.hard_threshold,
            "gpu_active_bytes": gpu,
            "phys_footprint_bytes": phys,
            "observed_bytes": obs,
            "utilization": util,
            "reclaim_pending": pending,
            "reclaim_runs": runs,
            "soft_admissions": soft_cnt,
            "hard_rejections": hard_cnt,
        }


def check_mid_prefill_pressure(
    manager: Optional[MemoryPressureManager],
    *,
    hot_pool: Any = None,
    disk_cache: Any = None,
    token_cache: Any = None,
    extra_checkpoints: Optional[List[Any]] = None,
) -> Optional[ReclaimStats]:
    """Check memory pressure between prefill chunks; reclaim on Soft/Hard and abort on persistent Hard.

    - `OK`: returns `None`.
    - `SOFT`: trims `extra_checkpoints` in-place (keeping only checkpoint 0 if present), runs
      `manager.reclaim(hot_pool=..., disk_cache=..., token_cache=..., hard=False)`, and returns stats.
    - `HARD`: drops all `extra_checkpoints` in-place, runs `manager.reclaim(..., hard=True)`,
      re-evaluates `manager.evaluate()`, and raises `MidPrefillMemoryPressureError` if STILL `HARD`.
    """
    if manager is None:
        return None
    level = manager.evaluate()
    if level == MemoryPressureLevel.OK:
        return None

    if level == MemoryPressureLevel.SOFT:
        if extra_checkpoints is not None and len(extra_checkpoints) > 1:
            del extra_checkpoints[1:]
        return manager.reclaim(
            hot_pool=hot_pool,
            disk_cache=disk_cache,
            token_cache=token_cache,
            hard=False,
        )

    # HARD pressure
    if extra_checkpoints is not None and len(extra_checkpoints) > 0:
        extra_checkpoints.clear()
    stats = manager.reclaim(
        hot_pool=hot_pool,
        disk_cache=disk_cache,
        token_cache=token_cache,
        hard=True,
    )
    after_level = manager.evaluate()
    if after_level == MemoryPressureLevel.HARD:
        _, _, obs = manager.measure()
        raise MidPrefillMemoryPressureError(
            f"Mid-prefill memory pressure remained HARD ({obs / GIB:.2f} GiB / "
            f"{manager.budget.ceiling_gb:.2f} GiB ceiling); retry shortly.",
            level=after_level,
            footprint_bytes=obs,
            ceiling_bytes=manager.budget.ceiling_bytes,
            retry_after_secs=manager.retry_after_secs,
        )
    return stats


__all__ = [
    "MIB",
    "GIB",
    "DEFAULT_SOFT_THRESHOLD",
    "DEFAULT_HARD_THRESHOLD",
    "DEFAULT_RETRY_AFTER_SECS",
    "MemoryPressureLevel",
    "MemoryPressureError",
    "MidPrefillMemoryPressureError",
    "MemoryBudget",
    "ReclaimStats",
    "MemoryPressureManager",
    "read_darwin_vm_pressure_level",
    "physical_memory_bytes",
    "default_memory_ceiling_bytes",
    "resolve_memory_ceiling_bytes",
    "get_process_phys_footprint_bytes",
    "current_gpu_active_bytes",
    "current_footprint_bytes",
    "get_metal_working_set_bytes",
    "configure_mlx_cb_env",
    "resolve_mlx_cache_limit_bytes",
    "configure_mlx_memory_limits",
    "resolve_prefill_step_tokens",
    "check_mid_prefill_pressure",
]
