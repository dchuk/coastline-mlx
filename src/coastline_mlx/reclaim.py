"""Jetsam-aware memory containment, tiered active reclaim, and MLX Metal limit tuning.

Ported from `oxil` v0.1.8 (`memory.rs`, `reclaim.rs`, and `bridge.cpp`):
  - `MemoryBudget`: computes macOS Jetsam-safe process memory ceilings
    `RAM - clamp(0.15 * RAM, 6 GiB, 16 GiB)` (floor `8 GiB`, overridable via
    `COASTLINE_MEMORY_CEILING_GB`) with Soft (`85%`) and Hard (`95%`) watermarks.
  - `current_footprint_bytes`: `max(mx.get_active_memory(), phys_footprint)` using
    Darwin Mach `task_vm_info.phys_footprint`.
  - `MemoryPressureManager`: tracks `soft_threshold`, `hard_threshold`, `reclaim_pending`,
    and runs an ascending-disruption 5-stage reclaim ladder stopping as soon as
    `used + headroom < soft`:
      0. Drain completed SSD writes + `mx.clear_cache()` (0 loss)
      1. Clear auxiliary CPU/token caches + `gc.collect()` + `mx.clear_cache()` (0 KV loss)
      2. `hot_pool.trim_checkpoints_all()` (keeps all live trailing sessions intact)
      3. `hot_pool.evict_lru_keeping_mru()` (keeps the MRU active conversation intact)
      4. (`hard=True` only, still `Hard`) `hot_pool.evict_all()` + `mx.clear_cache()`
  - `configure_mlx_memory_limits`: bounds `mx.set_cache_limit(...)` by Apple Metal
    `max_recommended_working_set_size` (or host RAM) across all model families.
  - `configure_mlx_cb_env`: tunes `MLX_MAX_MB_PER_BUFFER="4096"` (without raising
    `MLX_MAX_OPS_PER_BUFFER`) and `MLX_METAL_FAST_SYNCH="1"` prior to MLX init.

IMPORTANT: This module intentionally avoids importing `mlx.core` at module import time
so callers can invoke `configure_mlx_cb_env()` strictly before MLX initializes Metal.
"""

from __future__ import annotations

import gc
import os
import threading
from dataclasses import dataclass
from enum import Enum
from typing import Any, Callable, Dict, Optional, Tuple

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
    """Compute macOS Jetsam-safe default ceiling `RAM - clamp(0.15 * RAM, 6 GiB, 16 GiB)` (floor `8 GiB`)."""
    phys = physical_memory_bytes() if physical_bytes is None else int(physical_bytes)
    if phys <= 0:
        return 56 * GIB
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
    """Process memory budget with Soft (`85%`) and Hard (`95%`) Jetsam watermarks."""

    ceiling_bytes: int
    soft_threshold: float = DEFAULT_SOFT_THRESHOLD
    hard_threshold: float = DEFAULT_HARD_THRESHOLD
    retry_after_secs: int = DEFAULT_RETRY_AFTER_SECS

    @classmethod
    def for_host(
        cls,
        physical_bytes: Optional[int] = None,
        *,
        ceiling_gb: Optional[float] = None,
        soft_threshold: float = DEFAULT_SOFT_THRESHOLD,
        hard_threshold: float = DEFAULT_HARD_THRESHOLD,
        retry_after_secs: int = DEFAULT_RETRY_AFTER_SECS,
    ) -> "MemoryBudget":
        """Build a host-scaled `MemoryBudget` honoring `COASTLINE_MEMORY_CEILING_GB`."""
        ceiling = resolve_memory_ceiling_bytes(
            physical_bytes=physical_bytes,
            explicit_ceiling_gb=ceiling_gb,
        )
        return cls(
            ceiling_bytes=ceiling,
            soft_threshold=float(soft_threshold),
            hard_threshold=float(hard_threshold),
            retry_after_secs=max(1, int(retry_after_secs)),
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
    ) -> MemoryPressureLevel:
        """Evaluate pressure using `max(gpu_active, phys_footprint) + headroom_bytes`."""
        if self.ceiling_bytes <= 0:
            return MemoryPressureLevel.OK
        observed = max(0, int(gpu_active_bytes), int(phys_footprint_bytes)) + max(0, int(headroom_bytes))
        ratio = float(observed) / float(self.ceiling_bytes)
        if ratio >= self.hard_threshold:
            return MemoryPressureLevel.HARD
        if ratio >= self.soft_threshold:
            return MemoryPressureLevel.SOFT
        return MemoryPressureLevel.OK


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


def configure_mlx_cb_env() -> Dict[str, str]:
    """Tune MLX Metal command-buffer env vars before MLX init when `COASTLINE_MLX_CB_TUNE != '0'`.

    Sets `MLX_MAX_MB_PER_BUFFER="4096"` (WITHOUT raising `MLX_MAX_OPS_PER_BUFFER`, which
    regresses Qwen4/Loyal decode!) and `MLX_METAL_FAST_SYNCH="1"` via `os.environ.setdefault`
    so explicit user overrides always win.
    """
    raw_toggle = os.environ.get("COASTLINE_MLX_CB_TUNE", "1").strip().lower()
    if raw_toggle in _FALSY_ENV:
        return {}
    os.environ.setdefault("MLX_MAX_MB_PER_BUFFER", "4096")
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
    limit_bytes = resolve_mlx_cache_limit_bytes(
        explicit_cache_gb,
        model_family=model_family,
        working_set_bytes=working_set_bytes,
    )
    if limit_bytes is None or limit_bytes <= 0:
        return None
    mx = _get_mx()
    if hasattr(mx, "set_cache_limit"):
        mx.set_cache_limit(limit_bytes)
        return limit_bytes
    return None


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
    ) -> None:
        self.budget: MemoryBudget = budget if budget is not None else MemoryBudget.for_host()
        self._footprint_fn = footprint_fn
        self._gpu_active_fn = gpu_active_fn
        self._phys_footprint_fn = phys_footprint_fn
        self._clear_cache_fn = clear_cache_fn or _default_clear_mlx_cache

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

    def evaluate(self, *, headroom_bytes: int = 0) -> MemoryPressureLevel:
        """Evaluate current pressure level (optionally projecting `+ headroom_bytes`)."""
        gpu, phys, obs = self.measure()
        return self.budget.evaluate(obs, max(gpu, phys), headroom_bytes=headroom_bytes)

    def _is_below_soft(self, headroom_bytes: int = 0) -> bool:
        return self.evaluate(headroom_bytes=headroom_bytes) == MemoryPressureLevel.OK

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
        level_before = self.budget.evaluate(before_bytes, before_bytes, headroom_bytes=headroom_bytes)
        stats = ReclaimStats(
            stage_reached=0,
            footprint_before_bytes=before_bytes,
            level_before=level_before,
        )

        def _finish() -> ReclaimStats:
            _, _, after_bytes = self.measure()
            stats.footprint_after_bytes = after_bytes
            stats.level_after = self.budget.evaluate(after_bytes, after_bytes, headroom_bytes=headroom_bytes)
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
        if self._is_below_soft(headroom_bytes=headroom_bytes):
            return _finish()

        # Stage 2: trim unshared rewind checkpoints across every slot while keeping live sessions intact.
        stats.stage_reached = 2
        if hot_pool is not None and hasattr(hot_pool, "trim_checkpoints_all"):
            trimmed = int(hot_pool.trim_checkpoints_all())
            stats.checkpoints_trimmed = trimmed
            if trimmed > 0:
                gc.collect()
                self._clear_cache_fn()
                if self._is_below_soft(headroom_bytes=headroom_bytes):
                    return _finish()

        # Stage 3: evict older LRU hot sessions while preserving the MRU active conversation.
        stats.stage_reached = 3
        if hot_pool is not None and hasattr(hot_pool, "evict_lru_keeping_mru"):
            evicted_lru = int(hot_pool.evict_lru_keeping_mru())
            stats.lru_slots_evicted = evicted_lru
            if evicted_lru > 0:
                gc.collect()
                self._clear_cache_fn()
                if self._is_below_soft(headroom_bytes=headroom_bytes):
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
        level = self.budget.evaluate(obs, max(gpu, phys))
        ceiling = self.budget.ceiling_bytes
        util = round(float(obs) / float(ceiling), 4) if ceiling > 0 else 0.0
        with self._lock:
            pending = self._reclaim_pending
            runs = self.reclaim_runs
            soft_cnt = self.soft_admissions
            hard_cnt = self.hard_rejections
        return {
            "pressure": level.value,
            "ceiling_bytes": ceiling,
            "ceiling_gb": round(float(ceiling) / float(GIB), 3),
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


__all__ = [
    "MIB",
    "GIB",
    "DEFAULT_SOFT_THRESHOLD",
    "DEFAULT_HARD_THRESHOLD",
    "DEFAULT_RETRY_AFTER_SECS",
    "MemoryPressureLevel",
    "MemoryPressureError",
    "MemoryBudget",
    "ReclaimStats",
    "MemoryPressureManager",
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
]
