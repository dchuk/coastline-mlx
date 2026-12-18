"""Zero-dependency macOS Apple Silicon Runtime QoS primitives.

Eliminates two host-side scheduling latency penalties on Apple Silicon:

1. `MacOSWorkInterval`: Joins an Apple AudioToolbox real-time workgroup interval
   (`AudioWorkIntervalCreate` + `os_workgroup_join` / `os_workgroup_interval_start` /
   `os_workgroup_interval_finish` / `os_workgroup_leave`) via `ctypes` so macOS
   keeps the decode thread pinned to a performance core at peak clock across
   GPU readback -> host graph-build cycles. Fails open cleanly to a no-op if
   disabled (`COASTLINE_WORK_INTERVAL=0`), non-macOS, or symbols are unavailable.

2. `CPUPreramp`: Tracks idle duration between inference requests (`>= 100 ms`).
   When work resumes after idle, kicks a lightweight daemon helper thread running
   bounded ~10 us integer LCG spin chunks (capped at `60 ms` or stopped immediately
   on `notify_work_done()` / `shutdown()`) to pre-ramp Apple Silicon P-core DVFS
   frequency before single-threaded Python graph construction. Controlled by
   `COASTLINE_CPU_PRERAMP` (default `"1"` on macOS).
"""

from __future__ import annotations

import atexit
import ctypes
import os
import sys
import threading
import time
from typing import Any, Dict, Optional

OS_CLOCK_MACH_ABSOLUTE_TIME: int = 32
DEFAULT_WORK_INTERVAL_MS: float = 4.0
DEFAULT_PRERAMP_IDLE_MS: float = 100.0
DEFAULT_PRERAMP_MAX_SPIN_MS: float = 60.0
DEFAULT_PRERAMP_CHUNK_ITERS: int = 200

_FALSY = ("0", "false", "no", "off")


def _env_flag(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    norm = raw.strip().lower()
    if not norm:
        return default
    return norm not in _FALSY


def work_interval_enabled() -> bool:
    """Return True if macOS AudioToolbox work intervals are enabled (`COASTLINE_WORK_INTERVAL`)."""
    if sys.platform != "darwin":
        return False
    return _env_flag("COASTLINE_WORK_INTERVAL", True)


def work_interval_deadline_ms() -> float:
    """Return configured work interval period deadline in ms (`COASTLINE_WORK_INTERVAL_MS`, default 4.0)."""
    raw = os.environ.get("COASTLINE_WORK_INTERVAL_MS")
    if raw is not None:
        try:
            val = float(raw.strip())
            if 0.0 < val <= 100.0:
                return val
        except ValueError:
            pass
    return DEFAULT_WORK_INTERVAL_MS


def cpu_preramp_enabled() -> bool:
    """Return True if post-idle Apple Silicon P-core DVFS pre-ramp is enabled (`COASTLINE_CPU_PRERAMP`)."""
    if sys.platform != "darwin":
        return False
    return _env_flag("COASTLINE_CPU_PRERAMP", True)


# ==============================================================================
# 1. Darwin Workgroup Interval ctypes bindings
# ==============================================================================


class _MachTimebaseInfo(ctypes.Structure):
    _fields_ = [
        ("numer", ctypes.c_uint32),
        ("denom", ctypes.c_uint32),
    ]


class _DarwinWorkgroupAPI:
    """Resolved Darwin AudioToolbox + libSystem workgroup interval function pointers."""

    def __init__(
        self,
        *,
        create_fn: Any,
        join_fn: Any,
        leave_fn: Any,
        start_fn: Any,
        finish_fn: Any,
        release_fn: Optional[Any],
        timebase_fn: Any,
        mach_abs_fn: Any,
        numer: int,
        denom: int,
    ) -> None:
        self.create = create_fn
        self.join = join_fn
        self.leave = leave_fn
        self.start = start_fn
        self.finish = finish_fn
        self.release = release_fn
        self.timebase = timebase_fn
        self.mach_absolute_time = mach_abs_fn
        self.numer = max(1, int(numer))
        self.denom = max(1, int(denom))

    def ms_to_ticks(self, ms: float) -> int:
        nanos = max(0.0, float(ms)) * 1_000_000.0
        ticks = int(nanos * float(self.denom) / float(self.numer))
        return max(1, ticks)


_DARWIN_API_LOCK = threading.Lock()
_DARWIN_API_LOADED = False
_DARWIN_API: Optional[_DarwinWorkgroupAPI] = None


def _load_darwin_workgroup_api() -> Optional[_DarwinWorkgroupAPI]:
    """Lazily resolve Darwin AudioToolbox & libSystem workgroup symbols; never raises."""
    global _DARWIN_API_LOADED, _DARWIN_API
    if _DARWIN_API_LOADED:
        return _DARWIN_API
    with _DARWIN_API_LOCK:
        if _DARWIN_API_LOADED:
            return _DARWIN_API
        _DARWIN_API_LOADED = True
        if sys.platform != "darwin":
            _DARWIN_API = None
            return None
        try:
            audio = ctypes.CDLL(
                "/System/Library/Frameworks/AudioToolbox.framework/AudioToolbox"
            )
            libsystem = ctypes.CDLL("/usr/lib/libSystem.B.dylib")

            create_fn = audio.AudioWorkIntervalCreate
            create_fn.argtypes = [ctypes.c_char_p, ctypes.c_uint32, ctypes.c_void_p]
            create_fn.restype = ctypes.c_void_p

            join_fn = libsystem.os_workgroup_join
            join_fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
            join_fn.restype = ctypes.c_int32

            leave_fn = libsystem.os_workgroup_leave
            leave_fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
            leave_fn.restype = None

            start_fn = libsystem.os_workgroup_interval_start
            start_fn.argtypes = [
                ctypes.c_void_p,
                ctypes.c_uint64,
                ctypes.c_uint64,
                ctypes.c_void_p,
            ]
            start_fn.restype = ctypes.c_int32

            finish_fn = libsystem.os_workgroup_interval_finish
            finish_fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
            finish_fn.restype = ctypes.c_int32

            release_fn: Optional[Any]
            try:
                release_fn = libsystem.os_release
                release_fn.argtypes = [ctypes.c_void_p]
                release_fn.restype = None
            except AttributeError:
                release_fn = None

            timebase_fn = libsystem.mach_timebase_info
            timebase_fn.argtypes = [ctypes.POINTER(_MachTimebaseInfo)]
            timebase_fn.restype = ctypes.c_int32

            mach_abs_fn = libsystem.mach_absolute_time
            mach_abs_fn.argtypes = []
            mach_abs_fn.restype = ctypes.c_uint64

            tb = _MachTimebaseInfo()
            rc = int(timebase_fn(ctypes.byref(tb)))
            numer = int(tb.numer) if rc == 0 and tb.numer > 0 else 1
            denom = int(tb.denom) if rc == 0 and tb.denom > 0 else 1

            _DARWIN_API = _DarwinWorkgroupAPI(
                create_fn=create_fn,
                join_fn=join_fn,
                leave_fn=leave_fn,
                start_fn=start_fn,
                finish_fn=finish_fn,
                release_fn=release_fn,
                timebase_fn=timebase_fn,
                mach_abs_fn=mach_abs_fn,
                numer=numer,
                denom=denom,
            )
        except Exception:
            _DARWIN_API = None
        return _DARWIN_API


class MacOSWorkInterval:
    """Context manager / lifecycle guard for a macOS AudioToolbox OS workgroup interval.

    Joins the current thread to an audio real-time workgroup with a short deadline
    (default `4 ms`, `OS_CLOCK_MACH_ABSOLUTE_TIME = 32`). Call `restart_period()` right
    after GPU readback (`mx.eval`) before host graph construction so the Darwin scheduler
    keeps the thread on a P-core at full frequency.

    All C calls are guarded and fail open cleanly to a no-op on error or non-macOS hosts.
    """

    # Darwin LP64 `os_workgroup_join_token_s` is 40 bytes (`uint32 sig + char opaque[36]`).
    # Allocate 64 bytes (`8 * uint64`) for generous alignment & forward ABI headroom.
    _TOKEN_U64_COUNT: int = 8

    def __init__(
        self,
        *,
        name: str = "com.coastline.mlx.engine",
        deadline_ms: Optional[float] = None,
        enabled: Optional[bool] = None,
        release_on_exit: bool = True,
    ) -> None:
        self._enabled = work_interval_enabled() if enabled is None else bool(enabled)
        eff_ms = work_interval_deadline_ms() if deadline_ms is None else float(deadline_ms)
        self._deadline_ms = eff_ms if (0.0 < eff_ms <= 100.0) else DEFAULT_WORK_INTERVAL_MS
        self._name_bytes = str(name).encode("utf-8")
        self._release_on_exit = bool(release_on_exit)

        self._api: Optional[_DarwinWorkgroupAPI] = (
            _load_darwin_workgroup_api() if self._enabled else None
        )
        self._period_ticks: int = (
            self._api.ms_to_ticks(self._deadline_ms) if self._api is not None else 0
        )
        self._group: Optional[int] = None
        self._token = (ctypes.c_uint64 * self._TOKEN_U64_COUNT)()
        self._joined: bool = False
        self._joined_tid: Optional[int] = None
        self._period_open: bool = False

    @property
    def enabled(self) -> bool:
        return self._enabled

    @property
    def available(self) -> bool:
        return self._api is not None

    @property
    def active(self) -> bool:
        return self._joined

    @property
    def deadline_ms(self) -> float:
        return self._deadline_ms

    @property
    def period_ticks(self) -> int:
        return self._period_ticks

    def _open_period(self) -> bool:
        if self._api is None or self._group is None or not self._joined:
            return False
        try:
            now = int(self._api.mach_absolute_time())
            deadline = (now + self._period_ticks) & 0xFFFFFFFFFFFFFFFF
            rc = int(self._api.start(self._group, now, deadline, None))
            self._period_open = rc == 0
            return self._period_open
        except Exception:
            self._period_open = False
            return False

    def _close_period(self) -> None:
        if not self._period_open:
            return
        self._period_open = False
        if self._api is None or self._group is None:
            return
        try:
            self._api.finish(self._group, None)
        except Exception:
            pass

    def _release_group(self) -> None:
        grp = self._group
        self._group = None
        if grp is not None and self._api is not None and self._api.release is not None:
            try:
                self._api.release(grp)
            except Exception:
                pass

    def enter(self) -> bool:
        """Join the workgroup interval on the current OS thread and open the initial period."""
        if not self._enabled or self._api is None:
            return False
        if self._joined:
            return True
        try:
            if self._group is None:
                grp = self._api.create(self._name_bytes, OS_CLOCK_MACH_ABSOLUTE_TIME, None)
                if not grp:
                    return False
                self._group = int(grp)
            ctypes.memset(ctypes.byref(self._token), 0, ctypes.sizeof(self._token))
            rc = int(self._api.join(self._group, ctypes.byref(self._token)))
            if rc != 0:
                if self._release_on_exit:
                    self._release_group()
                return False
            self._joined = True
            self._joined_tid = threading.get_ident()
            self._open_period()
            return True
        except Exception:
            self._joined = False
            self._joined_tid = None
            self._period_open = False
            if self._release_on_exit:
                self._release_group()
            return False

    def restart_period(self) -> bool:
        """Finish the active work period and immediately start a fresh one from `mach_absolute_time()`."""
        if not self._joined or self._api is None or self._group is None:
            return False
        if self._joined_tid != threading.get_ident():
            return False
        self._close_period()
        return self._open_period()

    def exit(self) -> None:
        """Finish the active work period, leave the workgroup, and optionally release its handle."""
        if self._joined:
            same_thread = self._joined_tid == threading.get_ident()
            if same_thread:
                self._close_period()
                if self._api is not None and self._group is not None:
                    try:
                        self._api.leave(self._group, ctypes.byref(self._token))
                    except Exception:
                        pass
            self._joined = False
            self._joined_tid = None
            self._period_open = False
        if self._release_on_exit:
            self._release_group()

    def close(self) -> None:
        """Exit if joined and release any retained OS workgroup handle."""
        self.exit()
        self._release_group()

    def __enter__(self) -> "MacOSWorkInterval":
        self.enter()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.exit()

    def __del__(self) -> None:
        try:
            if self._group is not None and not self._joined:
                self._release_group()
        except Exception:
            pass


# ==============================================================================
# 2. Apple Silicon Post-Idle CPU P-Core DVFS Pre-Ramp
# ==============================================================================


class CPUPreramp:
    """Lightweight daemon helper eliminating Apple Silicon post-idle P-core DVFS ramp lag.

    After `>= idle_threshold_ms` (default `100 ms`) of inactivity, `notify_work_start()`
    wakes a parked daemon thread that executes bounded ~10 us integer LCG spin chunks
    for at most `max_spin_ms` (default `60 ms`) or until `notify_work_done()`, a newer
    `notify_work_start()`, or `shutdown()` cancels it.
    """

    def __init__(
        self,
        *,
        enabled: Optional[bool] = None,
        idle_threshold_ms: float = DEFAULT_PRERAMP_IDLE_MS,
        max_spin_ms: float = DEFAULT_PRERAMP_MAX_SPIN_MS,
        chunk_iters: int = DEFAULT_PRERAMP_CHUNK_ITERS,
    ) -> None:
        self._enabled_override: Optional[bool] = None if enabled is None else bool(enabled)
        self._idle_ms = max(0.0, float(idle_threshold_ms))
        self._max_spin_ms = max(1.0, float(max_spin_ms))
        self._idle_ns = int(self._idle_ms * 1_000_000.0)
        self._max_spin_ns = int(self._max_spin_ms * 1_000_000.0)
        self._chunk_iters = max(16, int(chunk_iters))

        self._cond = threading.Condition()
        self._last_active_ns: int = time.monotonic_ns()
        self._generation: int = 0
        self._spin_until_ns: int = 0
        self._spin_gen: int = 0
        self._started: bool = False
        self._stopped: bool = False
        self._thread: Optional[threading.Thread] = None

        self._spin_sink: int = 0
        self._spins: int = 0
        self._spun_ns: int = 0

    @property
    def enabled(self) -> bool:
        if self._enabled_override is not None:
            return self._enabled_override
        return cpu_preramp_enabled()

    @property
    def stopped(self) -> bool:
        return self._stopped

    @property
    def last_active_monotonic(self) -> float:
        return float(self._last_active_ns) / 1e9

    @last_active_monotonic.setter
    def last_active_monotonic(self, value_sec: float) -> None:
        with self._cond:
            self._last_active_ns = max(0, int(float(value_sec) * 1e9))

    def _start_thread_locked(self) -> None:
        if self._started or self._stopped:
            return
        self._started = True
        t = threading.Thread(target=self._run, name="coastline.cpu-preramp", daemon=True)
        self._thread = t
        t.start()

    def notify_work_start(self) -> bool:
        """Signal start of a host inference/graph-build step; wakes preramp if idle >= threshold.

        Returns True when a post-idle preramp spin was scheduled, else False.
        """
        if not self.enabled or self._stopped:
            return False
        now = time.monotonic_ns()
        with self._cond:
            if self._stopped:
                return False
            idle_elapsed = now - self._last_active_ns
            self._last_active_ns = now
            self._generation += 1
            if idle_elapsed >= self._idle_ns:
                self._spin_until_ns = now + self._max_spin_ns
                self._spin_gen = self._generation
                self._start_thread_locked()
                self._cond.notify()
                return True
            self._spin_until_ns = 0
            return False

    def notify_work_done(self) -> None:
        """Signal end of a host work step; immediately stops any active spin and refreshes idle clock."""
        if not self.enabled:
            return
        now = time.monotonic_ns()
        with self._cond:
            self._last_active_ns = now
            self._generation += 1
            self._spin_until_ns = 0

    def shutdown(self, timeout: float = 1.0) -> None:
        """Stop the helper thread cleanly and release resources (idempotent)."""
        with self._cond:
            self._stopped = True
            self._generation += 1
            self._spin_until_ns = 0
            self._cond.notify_all()
            thread = self._thread
        if thread is not None and thread.is_alive() and thread is not threading.current_thread():
            try:
                thread.join(timeout=max(0.0, float(timeout)))
            except Exception:
                pass

    def stats(self) -> Dict[str, Any]:
        with self._cond:
            return {
                "enabled": self.enabled,
                "stopped": self._stopped,
                "spins": self._spins,
                "spun_ms": round(self._spun_ns / 1e6, 3),
                "idle_threshold_ms": self._idle_ms,
                "max_spin_ms": self._max_spin_ms,
            }

    def __enter__(self) -> "CPUPreramp":
        self.notify_work_start()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.notify_work_done()

    def _run(self) -> None:
        while True:
            with self._cond:
                while not self._stopped:
                    now = time.monotonic_ns()
                    if self._spin_until_ns > now and self._spin_gen == self._generation:
                        until_ns = self._spin_until_ns
                        served_gen = self._spin_gen
                        self._spin_until_ns = 0
                        break
                    self._cond.wait()
                else:
                    return
            self._spin(until_ns, served_gen)

    def _spin(self, until_ns: int, served_gen: int) -> None:
        begin = time.monotonic_ns()
        x = 0x9E3779B97F4A7C15
        mask = 0xFFFFFFFFFFFFFFFF
        mul = 6364136223846793005
        inc = 1442695040888963407
        iters = self._chunk_iters

        while True:
            for _ in range(iters):
                x = (x * mul + inc) & mask
            if time.monotonic_ns() >= until_ns:
                break
            if self._stopped or self._generation != served_gen:
                break

        elapsed = max(0, time.monotonic_ns() - begin)
        with self._cond:
            self._spin_sink ^= x
            self._spins += 1
            self._spun_ns += elapsed


_SHARED_PRERAMP_LOCK = threading.Lock()
_SHARED_PRERAMP: Optional[CPUPreramp] = None


def get_shared_cpu_preramp() -> CPUPreramp:
    """Return the process-wide shared `CPUPreramp` instance (recreating if shut down)."""
    global _SHARED_PRERAMP
    with _SHARED_PRERAMP_LOCK:
        if _SHARED_PRERAMP is None or _SHARED_PRERAMP.stopped:
            _SHARED_PRERAMP = CPUPreramp()
        return _SHARED_PRERAMP


def shutdown_shared_cpu_preramp(timeout: float = 1.0) -> None:
    """Shut down the process-wide shared `CPUPreramp` instance if active."""
    global _SHARED_PRERAMP
    with _SHARED_PRERAMP_LOCK:
        inst = _SHARED_PRERAMP
        _SHARED_PRERAMP = None
    if inst is not None:
        inst.shutdown(timeout=timeout)


atexit.register(shutdown_shared_cpu_preramp)


__all__ = [
    "OS_CLOCK_MACH_ABSOLUTE_TIME",
    "DEFAULT_WORK_INTERVAL_MS",
    "DEFAULT_PRERAMP_IDLE_MS",
    "DEFAULT_PRERAMP_MAX_SPIN_MS",
    "work_interval_enabled",
    "work_interval_deadline_ms",
    "cpu_preramp_enabled",
    "MacOSWorkInterval",
    "CPUPreramp",
    "get_shared_cpu_preramp",
    "shutdown_shared_cpu_preramp",
]
