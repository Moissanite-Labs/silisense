#!/usr/bin/env python3
"""Thread-safe NVML shutdown guard and ISA -1 sentinel / u <= 128 overflow telemetry contract.

Pure Python 3 stdlib (read-only ctypes bindings only when live NVML is explicitly opened),
zero bare asserts, LF-only, R4-parity safe across -I -B, -I -O -B, and -I -B -W error.

Provides two fail-closed silicon telemetry guards:
  1. `ThreadSafeNvmlMonitor` & `validate_thread_safe_nvml_summary`:
     - Synchronizes all sampler mutations and summary reads under a `threading.Lock`.
     - Enforces a two-stage retry join on `__exit__` and strictly gates `nvmlShutdown()`
       behind `not thread.is_alive()`, refusing to tear down native NVML state while a
       polling thread is still alive.
     - Enforces strict post-`__exit__` `summary()`, full 0x7FF throttle-bit auditing,
       sampling-rate/duration/thermal bounds, and mandatory uncontrolled-laptop provenance tags.
  2. ISA Feature `-1` Unexecuted Sentinel & `u <= 128` `VPMADDUBSW` Overflow Contract:
     - Prevents false-zero SIMD parity illusions by requiring unexecuted ISA paths to report
       `ISA_METRIC_UNEXECUTED_SENTINEL = -1` and executed paths to report non-negative integers.
     - Proves and enforces the exact signed-16-bit `VPMADDUBSW` saturation boundary
       `u <= 128` (`2 * 128 * (-128) = -32768` exact vs `u = 129 -> -33024` clamped to
       `-32768`, drift `+256`) across AVX2, AVX-512BW, and AVX-512VNNI telemetry payloads.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Mapping, Sequence
import ctypes
import hashlib
import json
import math
from pathlib import Path
import sys
import threading
import time
from typing import Any, Protocol

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from silisense.errors import HardwareExitCode, SiliSenseValueError
from silisense.nvml_profiler import (
    ENERGY_CONTROL_TAG,
    ENERGY_DISCLAIMER,
    NVML_TEMPERATURE_GPU,
    THROTTLE_KNOWN_MASK,
    UINT64_LIMIT,
)

NVML_THREAD_GUARD_SCHEMA = "silisense.nvml.thread_guard_summary.v1"
NVML_THREAD_GUARD_SELFTEST_SCHEMA = "silisense.nvml.thread_guard_selftest.v1"
ISA_U128_CONTRACT_SCHEMA = "silisense.isa.u128_overflow_contract.v1"

DEFAULT_MIN_SAMPLES = 10
DEFAULT_MIN_HZ = 50.0
DEFAULT_MAX_HZ = 500.0
DEFAULT_MAX_DURATION_S = 86400.0
DEFAULT_MAX_TEMP_C = 115.0
DEFAULT_JOIN_TIMEOUT_S = 2.0
DEFAULT_RETRY_JOIN_CAP_S = 3.0

ISA_METRIC_UNEXECUTED_SENTINEL = -1
REQUIRED_ISA_FEATURE_KEYS: tuple[str, ...] = (
    "avx2",
    "avx512f",
    "avx512bw",
    "avx512vl",
    "avx512vnni",
)

MADDUBS_SAFE_U_MAX = 128
MADDUBS_S8_MIN = -128
MADDUBS_S8_MAX = 127
MADDUBS_I16_MIN = -32768
MADDUBS_I16_MAX = 32767
MADDUBS_RC_OK = 0
MADDUBS_RC_BAD_ARG = -1
MADDUBS_RC_U8_SAT_OVERFLOW = -2


class NvmlThreadGuardError(SiliSenseValueError):
    """Fail-closed error for NVML lifecycle thread-safety and ISA/overflow telemetry contracts."""

    def __init__(
        self,
        code: str,
        message: str,
        exit_code: HardwareExitCode = HardwareExitCode.SIGNAL_GATE_FAIL,
    ) -> None:
        super().__init__(code, message, exit_code=exit_code)


def _require_guard(
    condition: bool,
    code: str,
    message: str,
    *,
    exit_code: HardwareExitCode = HardwareExitCode.SIGNAL_GATE_FAIL,
) -> None:
    if not condition:
        raise NvmlThreadGuardError(code, message, exit_code=exit_code)


def _require_strict_int(
    val: Any,
    name: str,
    *,
    minimum: int | None = None,
    maximum: int | None = None,
    code: str = "ERR_GUARD_INVALID_ARG",
) -> int:
    _require_guard(
        type(val) is int,
        code,
        f"{name} must be strict int (not {type(val).__name__})",
        exit_code=HardwareExitCode.PREFLIGHT_FAIL,
    )
    if minimum is not None:
        _require_guard(
            val >= minimum,
            code,
            f"{name} must be >= {minimum}, got {val}",
            exit_code=HardwareExitCode.PREFLIGHT_FAIL,
        )
    if maximum is not None:
        _require_guard(
            val <= maximum,
            code,
            f"{name} must be <= {maximum}, got {val}",
            exit_code=HardwareExitCode.PREFLIGHT_FAIL,
        )
    return val


def _require_finite_float(
    val: Any,
    name: str,
    *,
    allow_zero: bool = False,
    maximum: float | None = None,
    code: str = "ERR_GUARD_INVALID_ARG",
) -> float:
    _require_guard(
        type(val) in (int, float),
        code,
        f"{name} must be int or float (not {type(val).__name__})",
        exit_code=HardwareExitCode.PREFLIGHT_FAIL,
    )
    fval = float(val)
    _require_guard(
        math.isfinite(fval),
        "ERR_GUARD_NON_FINITE",
        f"{name} must be finite, got {val!r}",
    )
    if allow_zero:
        _require_guard(fval >= 0.0, code, f"{name} must be >= 0, got {fval}")
    else:
        _require_guard(fval > 0.0, code, f"{name} must be > 0, got {fval}")
    if maximum is not None:
        _require_guard(fval <= maximum, code, f"{name} must be <= {maximum}, got {fval}")
    return fval


def canonical_guard_sha256(payload: Mapping[str, Any], *, exclude_key: str = "summary_sha256") -> str:
    """Deterministic ASCII SHA-256 hex digest of a guard telemetry payload."""
    filtered = {k: v for k, v in payload.items() if k != exclude_key}
    raw = json.dumps(filtered, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("ascii")
    return hashlib.sha256(raw).hexdigest()


# ---------------------------------------------------------------------------
# Part 1: Thread-Safe NVML Lifecycle & Pre-nvmlShutdown() is_alive() Guard
# ---------------------------------------------------------------------------

class GuardedNvmlBackend(Protocol):
    """Minimal read-only NVML backend interface for thread-safe lifecycle management."""

    def init(self) -> None: ...
    def open_device(self, device_index: int) -> None: ...
    def poll_once(self) -> tuple[int | None, int | None, int | None]: ...
    def shutdown(self) -> None: ...


class CtypesGuardedNvmlBackend:
    """Strictly read-only ctypes NVML backend (zero mutation symbols; never loaded in CPU tests)."""

    def __init__(self, library_names: Sequence[str] = ("libnvidia-ml.so.1", "/usr/lib/libnvidia-ml.so.1")) -> None:
        self._library_names = tuple(str(name) for name in library_names)
        self._lib: Any = None
        self._handle = ctypes.c_void_p()
        self._inited = False

    def init(self) -> None:
        last_err: OSError | None = None
        lib: Any = None
        for name in self._library_names:
            try:
                lib = ctypes.CDLL(name)
                break
            except OSError as exc:
                last_err = exc
        if lib is None:
            raise NvmlThreadGuardError(
                "ERR_NVML_LIBRARY_LOAD",
                f"Cannot load NVML library from {self._library_names}: {last_err}",
                exit_code=HardwareExitCode.INFRA_ERROR,
            )
        try:
            lib.nvmlInit_v2.argtypes = []
            lib.nvmlInit_v2.restype = ctypes.c_int
            lib.nvmlShutdown.argtypes = []
            lib.nvmlShutdown.restype = ctypes.c_int
            lib.nvmlDeviceGetHandleByIndex_v2.argtypes = [ctypes.c_uint, ctypes.POINTER(ctypes.c_void_p)]
            lib.nvmlDeviceGetHandleByIndex_v2.restype = ctypes.c_int
            lib.nvmlDeviceGetPowerUsage.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint)]
            lib.nvmlDeviceGetPowerUsage.restype = ctypes.c_int
            lib.nvmlDeviceGetTemperature.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_uint)]
            lib.nvmlDeviceGetTemperature.restype = ctypes.c_int
            lib.nvmlDeviceGetCurrentClocksThrottleReasons.argtypes = [
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_ulonglong),
            ]
            lib.nvmlDeviceGetCurrentClocksThrottleReasons.restype = ctypes.c_int
        except AttributeError as exc:
            raise NvmlThreadGuardError(
                "ERR_NVML_SYMBOL_MISSING",
                f"Missing read-only NVML symbol: {exc}",
                exit_code=HardwareExitCode.INFRA_ERROR,
            ) from exc

        rc = int(lib.nvmlInit_v2())
        _require_guard(
            rc == 0,
            "ERR_NVML_INIT_FAILED",
            f"nvmlInit_v2 returned rc={rc}",
            exit_code=HardwareExitCode.INFRA_ERROR,
        )
        self._lib = lib
        self._inited = True

    def open_device(self, device_index: int) -> None:
        idx = _require_strict_int(device_index, "device_index", minimum=0)
        _require_guard(
            self._inited and self._lib is not None,
            "ERR_NVML_NOT_INITED",
            "NVML backend must be initialized before open_device",
            exit_code=HardwareExitCode.INFRA_ERROR,
        )
        handle = ctypes.c_void_p()
        rc = int(self._lib.nvmlDeviceGetHandleByIndex_v2(ctypes.c_uint(idx), ctypes.byref(handle)))
        _require_guard(
            rc == 0,
            "ERR_NVML_HANDLE_FAILED",
            f"nvmlDeviceGetHandleByIndex_v2({idx}) returned rc={rc}",
            exit_code=HardwareExitCode.INFRA_ERROR,
        )
        self._handle = handle

    def poll_once(self) -> tuple[int | None, int | None, int | None]:
        _require_guard(
            self._inited and self._lib is not None and bool(self._handle.value),
            "ERR_NVML_NOT_OPEN",
            "NVML device handle is not open",
            exit_code=HardwareExitCode.INFRA_ERROR,
        )
        pw = ctypes.c_uint(0)
        tp = ctypes.c_uint(0)
        th = ctypes.c_ulonglong(0)
        rc_p = int(self._lib.nvmlDeviceGetPowerUsage(self._handle, ctypes.byref(pw)))
        rc_t = int(self._lib.nvmlDeviceGetTemperature(self._handle, NVML_TEMPERATURE_GPU, ctypes.byref(tp)))
        rc_th = int(self._lib.nvmlDeviceGetCurrentClocksThrottleReasons(self._handle, ctypes.byref(th)))
        return (
            int(pw.value) if rc_p == 0 else None,
            int(tp.value) if rc_t == 0 else None,
            int(th.value) if rc_th == 0 else None,
        )

    def shutdown(self) -> None:
        if self._inited and self._lib is not None:
            try:
                rc = int(self._lib.nvmlShutdown())
                _require_guard(
                    rc == 0,
                    "ERR_NVML_SHUTDOWN_FAILED",
                    f"nvmlShutdown returned rc={rc}",
                    exit_code=HardwareExitCode.INFRA_ERROR,
                )
            finally:
                self._inited = False
                self._handle = ctypes.c_void_p()
                self._lib = None


def compute_retry_join_timeout_s(join_timeout_s: float, *, retry_cap_s: float = DEFAULT_RETRY_JOIN_CAP_S) -> float:
    """Compute bounded second-stage retry join timeout: min(retry_cap_s, max(0.05, 1.5 * join_timeout_s))."""
    base = _require_finite_float(join_timeout_s, "join_timeout_s", allow_zero=False, maximum=10.0)
    cap = _require_finite_float(retry_cap_s, "retry_cap_s", allow_zero=False, maximum=10.0)
    return min(cap, max(0.05, base * 1.5))


class ThreadSafeNvmlMonitor:
    """Thread-safe NVML sampler enforcing Lock synchronization, retry join, and pre-shutdown !is_alive()."""

    def __init__(
        self,
        device_index: int = 0,
        sample_hz: float = 100.0,
        *,
        backend: GuardedNvmlBackend | None = None,
        clock_fn: Callable[[], float] = time.monotonic,
        known_throttle_mask: int = THROTTLE_KNOWN_MASK,
        min_samples: int = DEFAULT_MIN_SAMPLES,
        min_hz: float = DEFAULT_MIN_HZ,
        max_hz: float = DEFAULT_MAX_HZ,
        max_duration_s: float = DEFAULT_MAX_DURATION_S,
        max_temp_c: float = DEFAULT_MAX_TEMP_C,
        join_timeout_s: float = DEFAULT_JOIN_TIMEOUT_S,
        retry_join_cap_s: float = DEFAULT_RETRY_JOIN_CAP_S,
    ) -> None:
        self.device_index = _require_strict_int(device_index, "device_index", minimum=0)
        self.sample_hz = _require_finite_float(sample_hz, "sample_hz", allow_zero=False, maximum=DEFAULT_MAX_HZ)
        self.known_throttle_mask = _require_strict_int(
            known_throttle_mask,
            "known_throttle_mask",
            minimum=0,
            maximum=UINT64_LIMIT - 1,
        )
        self.min_samples = _require_strict_int(min_samples, "min_samples", minimum=1)
        self.min_hz = _require_finite_float(min_hz, "min_hz", allow_zero=False, maximum=DEFAULT_MAX_HZ)
        self.max_hz = _require_finite_float(max_hz, "max_hz", allow_zero=False, maximum=1000.0)
        _require_guard(
            self.min_hz <= self.max_hz,
            "ERR_GUARD_INVALID_ARG",
            f"min_hz ({self.min_hz}) must be <= max_hz ({self.max_hz})",
            exit_code=HardwareExitCode.PREFLIGHT_FAIL,
        )
        self.max_duration_s = _require_finite_float(max_duration_s, "max_duration_s", allow_zero=False)
        self.max_temp_c = _require_finite_float(max_temp_c, "max_temp_c", allow_zero=False, maximum=150.0)
        self.join_timeout_s = _require_finite_float(join_timeout_s, "join_timeout_s", allow_zero=False, maximum=10.0)
        self.retry_join_cap_s = _require_finite_float(retry_join_cap_s, "retry_join_cap_s", allow_zero=False, maximum=10.0)
        _require_guard(callable(clock_fn), "ERR_GUARD_INVALID_ARG", "clock_fn must be callable")

        self._backend: GuardedNvmlBackend = CtypesGuardedNvmlBackend() if backend is None else backend
        self._clock_fn = clock_fn
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

        self.samples_mw: list[int] = []
        self.temps_c: list[int] = []
        self.throttle_or_mask: int = 0
        self.power_getter_fails: int = 0
        self.temp_getter_fails: int = 0
        self.throttle_getter_fails: int = 0
        self.t_start: float | None = None
        self.t_end: float | None = None

        self._nvml_inited = False
        self._exited = False
        self._thread_stopped = False
        self._shutdown_ok = False
        self._shutdown_deferred_thread_alive = False
        self._join_attempts = 0

    def _record_poll_result(
        self,
        power_mw: int | None,
        temp_c: int | None,
        throttle_mask: int | None,
    ) -> None:
        with self._lock:
            if type(power_mw) is int and power_mw >= 0:
                self.samples_mw.append(power_mw)
            else:
                self.power_getter_fails += 1

            if type(temp_c) is int and temp_c >= 0:
                self.temps_c.append(temp_c)
            else:
                self.temp_getter_fails += 1

            if type(throttle_mask) is int and 0 <= throttle_mask < UINT64_LIMIT:
                self.throttle_or_mask |= throttle_mask
            else:
                self.throttle_getter_fails += 1

    def _poll_loop(self) -> None:
        period = 1.0 / self.sample_hz
        while not self._stop_event.is_set():
            try:
                pw, tp, th = self._backend.poll_once()
            except Exception:
                pw, tp, th = None, None, None
            self._record_poll_result(pw, tp, th)
            self._stop_event.wait(period)

    def __enter__(self) -> "ThreadSafeNvmlMonitor":
        self._backend.init()
        self._nvml_inited = True
        try:
            self._backend.open_device(self.device_index)
            with self._lock:
                self._stop_event.clear()
                self.samples_mw.clear()
                self.temps_c.clear()
                self.throttle_or_mask = 0
                self.power_getter_fails = 0
                self.temp_getter_fails = 0
                self.throttle_getter_fails = 0
                self._exited = False
                self._thread_stopped = False
                self._shutdown_ok = False
                self._shutdown_deferred_thread_alive = False
                self._join_attempts = 0
                self.t_start = float(self._clock_fn())
                self.t_end = None

            self._thread = threading.Thread(
                target=self._poll_loop,
                name="silisense-nvml-poll",
                daemon=True,
            )
            self._thread.start()
            return self
        except Exception:
            self._stop_event.set()
            if self._nvml_inited:
                try:
                    self._backend.shutdown()
                except Exception:
                    pass
                self._nvml_inited = False
            raise

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self._stop_event.set()
        join_attempts = 0
        if self._thread is not None:
            join_attempts = 1
            self._thread.join(timeout=self.join_timeout_s)
            if self._thread.is_alive():
                join_attempts = 2
                retry_t = compute_retry_join_timeout_s(
                    self.join_timeout_s,
                    retry_cap_s=self.retry_join_cap_s,
                )
                self._thread.join(timeout=retry_t)

        stopped = self._thread is None or (not self._thread.is_alive())
        shutdown_ok = True
        shutdown_deferred = False

        if self._nvml_inited:
            if stopped:
                try:
                    self._backend.shutdown()
                    self._nvml_inited = False
                except Exception:
                    shutdown_ok = False
            else:
                # HARD INVARIANT: Never invoke nvmlShutdown() while poll thread is still alive.
                shutdown_ok = False
                shutdown_deferred = True

        with self._lock:
            self.t_end = float(self._clock_fn())
            self._join_attempts = join_attempts
            self._thread_stopped = stopped
            self._shutdown_ok = shutdown_ok
            self._shutdown_deferred_thread_alive = shutdown_deferred
            self._exited = True

    def summary(self, tokens: int) -> dict[str, Any]:
        """Return fail-closed, lock-synchronized telemetry summary strictly AFTER __exit__."""
        tok = _require_strict_int(tokens, "tokens", minimum=1)
        with self._lock:
            _require_guard(
                self._exited,
                "ERR_NVML_PRE_EXIT_SUMMARY",
                "ThreadSafeNvmlMonitor.summary() must run strictly after __exit__",
            )
            _require_guard(
                self.t_start is not None and self.t_end is not None,
                "ERR_NVML_MISSING_TIMESTAMPS",
                "Missing NVML start/end timestamps",
            )
            t_start = float(self.t_start)
            t_end = float(self.t_end)
            stopped_now = bool(self._thread_stopped and (self._thread is None or not self._thread.is_alive()))
            shutdown_ok = bool(self._shutdown_ok and not self._nvml_inited)
            shutdown_deferred = bool(self._shutdown_deferred_thread_alive)
            join_attempts = int(self._join_attempts)
            n_samp = len(self.samples_mw)
            _require_guard(
                n_samp >= 1,
                "ERR_NVML_ZERO_SAMPLES",
                "Zero NVML power samples captured",
            )
            avg_w = (sum(self.samples_mw) / float(n_samp)) * 1e-3
            peak_t = float(max(self.temps_c)) if self.temps_c else 0.0
            mean_t = (sum(self.temps_c) / float(len(self.temps_c))) if self.temps_c else 0.0
            th_mask = int(self.throttle_or_mask)
            p_fails = int(self.power_getter_fails)
            t_fails = int(self.temp_getter_fails)
            th_fails = int(self.throttle_getter_fails)

        _require_guard(
            math.isfinite(t_start) and math.isfinite(t_end) and t_end > t_start,
            "ERR_NVML_NON_MONOTONIC_DURATION",
            f"Non-positive NVML duration: t_start={t_start}, t_end={t_end}",
        )
        dur = t_end - t_start
        energy_j = avg_w * dur
        hz = float(n_samp) / dur
        unknown_th = int(th_mask & (~self.known_throttle_mask))

        telemetry_complete = bool(
            stopped_now
            and shutdown_ok
            and (not shutdown_deferred)
            and p_fails == 0
            and t_fails == 0
            and th_fails == 0
            and unknown_th == 0
            and n_samp >= self.min_samples
            and self.min_hz <= hz <= self.max_hz
            and 0.0 < dur <= self.max_duration_s
            and avg_w > 0.0
            and energy_j > 0.0
            and 0.0 < peak_t <= self.max_temp_c
        )

        payload: dict[str, Any] = {
            "schema": NVML_THREAD_GUARD_SCHEMA,
            "energy_power_status": ENERGY_CONTROL_TAG,
            "energy_disclaimer": ENERGY_DISCLAIMER,
            "duration_s": round(dur, 6),
            "tokens_processed": tok,
            "nvml_samples": n_samp,
            "nvml_hz": round(hz, 4),
            "nvml_avg_power_w": round(avg_w, 4),
            "energy_j_total": round(energy_j, 6),
            "energy_j_per_tok": round(energy_j / float(tok), 6),
            "energy_tok_per_j": round(float(tok) / energy_j, 4) if energy_j > 0.0 else 0.0,
            "energy_wh_run": round(energy_j / 3600.0, 6),
            "peak_temp_c": round(peak_t, 2),
            "mean_temp_c": round(mean_t, 2),
            "throttle_reasons_mask": th_mask,
            "unknown_throttle_bits": unknown_th,
            "power_getter_fails": p_fails,
            "temp_getter_fails": t_fails,
            "throttle_getter_fails": th_fails,
            "thread_stopped": stopped_now,
            "shutdown_ok": shutdown_ok,
            "shutdown_deferred_thread_alive": shutdown_deferred,
            "join_attempts": join_attempts,
            "telemetry_complete": telemetry_complete,
        }
        payload["summary_sha256"] = canonical_guard_sha256(payload)
        return payload


def validate_thread_safe_nvml_summary(
    report: Mapping[str, Any],
    *,
    min_samples: int = DEFAULT_MIN_SAMPLES,
    min_hz: float = DEFAULT_MIN_HZ,
    max_hz: float = DEFAULT_MAX_HZ,
    max_duration_s: float = DEFAULT_MAX_DURATION_S,
    max_temp_c: float = DEFAULT_MAX_TEMP_C,
    min_tokens: int = 1,
    verify_sha256: bool = True,
) -> Mapping[str, Any]:
    """Fail-closed verifier for ThreadSafeNvmlMonitor telemetry summaries."""
    _require_guard(isinstance(report, Mapping), "ERR_NVML_SCHEMA", "Summary report must be a mapping")
    _require_guard(
        report.get("schema") == NVML_THREAD_GUARD_SCHEMA,
        "ERR_NVML_SCHEMA",
        f"Unexpected schema: {report.get('schema')!r}",
    )
    _require_guard(
        report.get("energy_power_status") == ENERGY_CONTROL_TAG,
        "ERR_NVML_STATUS_TAG",
        f"energy_power_status must equal {ENERGY_CONTROL_TAG!r}",
    )
    _require_guard(
        report.get("energy_disclaimer") == ENERGY_DISCLAIMER,
        "ERR_NVML_DISCLAIMER",
        "Missing or altered mandatory uncontrolled-laptop energy disclaimer",
    )
    _require_guard(
        report.get("thread_stopped") is True,
        "ERR_NVML_THREAD_ALIVE",
        "NVML polling thread did not stop cleanly prior to shutdown",
    )
    _require_guard(
        report.get("shutdown_ok") is True and report.get("shutdown_deferred_thread_alive") is False,
        "ERR_NVML_SHUTDOWN_INCOMPLETE",
        "NVML shutdown did not complete safely after thread stop",
    )
    _require_guard(
        report.get("telemetry_complete") is True,
        "ERR_NVML_TELEMETRY_INCOMPLETE",
        "NVML summary marked telemetry_complete=False",
    )

    min_s = _require_strict_int(min_samples, "min_samples", minimum=1)
    min_t = _require_strict_int(min_tokens, "min_tokens", minimum=1)
    n_samp = _require_strict_int(report.get("nvml_samples"), "nvml_samples", minimum=min_s, code="ERR_NVML_SAMPLES")
    toks = _require_strict_int(report.get("tokens_processed"), "tokens_processed", minimum=min_t, code="ERR_NVML_TOKENS")
    _ = (n_samp, toks)

    for fail_key in ("power_getter_fails", "temp_getter_fails", "throttle_getter_fails"):
        cnt = _require_strict_int(report.get(fail_key), fail_key, minimum=0, code="ERR_NVML_GETTER_FAIL")
        _require_guard(cnt == 0, "ERR_NVML_GETTER_FAIL", f"{fail_key} must be 0, got {cnt}")

    th_mask = _require_strict_int(
        report.get("throttle_reasons_mask"),
        "throttle_reasons_mask",
        minimum=0,
        maximum=UINT64_LIMIT - 1,
        code="ERR_NVML_THROTTLE_MASK",
    )
    unk = _require_strict_int(
        report.get("unknown_throttle_bits"),
        "unknown_throttle_bits",
        minimum=0,
        maximum=UINT64_LIMIT - 1,
        code="ERR_NVML_UNKNOWN_THROTTLE",
    )
    _require_guard(
        unk == 0 and (th_mask & (~THROTTLE_KNOWN_MASK)) == 0,
        "ERR_NVML_UNKNOWN_THROTTLE",
        f"Unknown NVML throttle bits detected: mask=0x{th_mask:x}, unknown=0x{unk:x}",
    )

    hz = _require_finite_float(report.get("nvml_hz"), "nvml_hz", allow_zero=False, code="ERR_NVML_HZ_BOUNDS")
    _require_guard(
        min_hz <= hz <= max_hz,
        "ERR_NVML_HZ_BOUNDS",
        f"nvml_hz {hz} outside [{min_hz}, {max_hz}]",
    )
    dur = _require_finite_float(report.get("duration_s"), "duration_s", allow_zero=False, code="ERR_NVML_DURATION_BOUNDS")
    _require_guard(
        dur <= max_duration_s,
        "ERR_NVML_DURATION_BOUNDS",
        f"duration_s {dur} exceeds {max_duration_s}",
    )
    peak_t = _require_finite_float(report.get("peak_temp_c"), "peak_temp_c", allow_zero=False, code="ERR_NVML_TEMP_BOUNDS")
    _require_guard(
        peak_t <= max_temp_c,
        "ERR_NVML_TEMP_BOUNDS",
        f"peak_temp_c {peak_t} exceeds {max_temp_c}",
        exit_code=HardwareExitCode.THERMAL_STOP,
    )
    avg_w = _require_finite_float(report.get("nvml_avg_power_w"), "nvml_avg_power_w", allow_zero=False, code="ERR_NVML_POWER_BOUNDS")
    energy_j = _require_finite_float(report.get("energy_j_total"), "energy_j_total", allow_zero=False, code="ERR_NVML_ENERGY_BOUNDS")
    _ = (avg_w, energy_j)

    if verify_sha256:
        expected_sha = canonical_guard_sha256(report)
        _require_guard(
            report.get("summary_sha256") == expected_sha,
            "ERR_NVML_SHA_MISMATCH",
            "ThreadSafeNvmlMonitor summary_sha256 mismatch",
        )
    return report


# ---------------------------------------------------------------------------
# Part 2: ISA Feature -1 Sentinel & u <= 128 VPMADDUBSW Overflow Contract
# ---------------------------------------------------------------------------

def prove_maddubs_u128_ceiling_exact() -> dict[str, int]:
    """Exhaustive pure-integer proof that u <= 128 is the exact VPMADDUBSW non-saturation ceiling."""
    u_safe_max = -1
    for u_hi in range(0, 256):
        worst_neg = 2 * u_hi * MADDUBS_S8_MIN
        worst_pos = 2 * u_hi * MADDUBS_S8_MAX
        if worst_neg >= MADDUBS_I16_MIN and worst_pos <= MADDUBS_I16_MAX:
            u_safe_max = u_hi

    _require_guard(
        u_safe_max == MADDUBS_SAFE_U_MAX,
        "ERR_MADDUBS_PROOF",
        f"Expected VPMADDUBSW safe ceiling {MADDUBS_SAFE_U_MAX}, computed {u_safe_max}",
    )
    u128_worst_neg = 2 * MADDUBS_SAFE_U_MAX * MADDUBS_S8_MIN
    u128_worst_pos = 2 * MADDUBS_SAFE_U_MAX * MADDUBS_S8_MAX
    u129_worst_neg_exact = 2 * (MADDUBS_SAFE_U_MAX + 1) * MADDUBS_S8_MIN
    u129_worst_neg_sat = MADDUBS_I16_MIN
    u129_drift = u129_worst_neg_sat - u129_worst_neg_exact
    return {
        "u_safe_max": u_safe_max,
        "u128_worst_neg": u128_worst_neg,
        "u128_worst_pos": u128_worst_pos,
        "u129_worst_neg_exact": u129_worst_neg_exact,
        "u129_worst_neg_sat": u129_worst_neg_sat,
        "u129_saturation_drift": u129_drift,
    }


def check_maddubs_u8_domain(values: Sequence[int]) -> dict[str, Any]:
    """Audit unsigned 8-bit activation vector against the VPMADDUBSW u <= 128 saturation ceiling.

    Returns rc=0 when all lanes satisfy 0 <= u <= 128, and rc=-2 (MADDUBS_RC_U8_SAT_OVERFLOW)
    on the first lane exceeding 128. Raises NvmlThreadGuardError on malformed inputs (empty,
    non-int/bool, or out-of-u8 values).
    """
    _require_guard(
        isinstance(values, Sequence) and not isinstance(values, (str, bytes, bytearray)),
        "ERR_MADDUBS_BAD_ARG",
        "values must be a sequence of strict integers",
        exit_code=HardwareExitCode.PREFLIGHT_FAIL,
    )
    _require_guard(
        len(values) > 0,
        "ERR_MADDUBS_BAD_ARG",
        "values must be non-empty",
        exit_code=HardwareExitCode.PREFLIGHT_FAIL,
    )
    max_val = 0
    first_overflow_idx: int | None = None
    first_overflow_val: int | None = None
    for idx, elem in enumerate(values):
        val = _require_strict_int(
            elem,
            f"values[{idx}]",
            minimum=0,
            maximum=255,
            code="ERR_MADDUBS_OUT_OF_U8",
        )
        if val > max_val:
            max_val = val
        if val > MADDUBS_SAFE_U_MAX and first_overflow_idx is None:
            first_overflow_idx = idx
            first_overflow_val = val

    if first_overflow_idx is not None:
        return {
            "rc": MADDUBS_RC_U8_SAT_OVERFLOW,
            "safe": False,
            "length": len(values),
            "max_u": max_val,
            "u_safe_max": MADDUBS_SAFE_U_MAX,
            "first_overflow_index": first_overflow_idx,
            "first_overflow_value": first_overflow_val,
        }
    return {
        "rc": MADDUBS_RC_OK,
        "safe": True,
        "length": len(values),
        "max_u": max_val,
        "u_safe_max": MADDUBS_SAFE_U_MAX,
        "first_overflow_index": None,
        "first_overflow_value": None,
    }


def require_maddubs_u8_domain(values: Sequence[int]) -> dict[str, Any]:
    """Fail-closed wrapper around check_maddubs_u8_domain raising ERR_U8_SAT_OVERFLOW if u > 128."""
    status = check_maddubs_u8_domain(values)
    _require_guard(
        status["rc"] == MADDUBS_RC_OK,
        "ERR_U8_SAT_OVERFLOW",
        f"Unsigned activation lane {status['first_overflow_index']} value {status['first_overflow_value']} exceeds VPMADDUBSW safe max {MADDUBS_SAFE_U_MAX}",
    )
    return status


def validate_cpu_features(
    cpu_features: Mapping[str, Any],
    *,
    require_features: Sequence[str] = (),
    enforce_x86_hierarchy: bool = True,
) -> dict[str, int]:
    """Validate binary {0, 1} CPU SIMD feature map and x86 ISA dependency hierarchy."""
    _require_guard(
        isinstance(cpu_features, Mapping),
        "ERR_ISA_FEATURES_TYPE",
        "cpu_features must be a mapping",
        exit_code=HardwareExitCode.PREFLIGHT_FAIL,
    )
    extra_keys = sorted(set(cpu_features.keys()) - set(REQUIRED_ISA_FEATURE_KEYS))
    _require_guard(
        not extra_keys,
        "ERR_ISA_UNKNOWN_KEY",
        f"Unexpected cpu_features keys: {extra_keys}",
        exit_code=HardwareExitCode.PREFLIGHT_FAIL,
    )
    normalized: dict[str, int] = {}
    for key in REQUIRED_ISA_FEATURE_KEYS:
        _require_guard(
            key in cpu_features,
            "ERR_ISA_MISSING_KEY",
            f"Missing cpu_features key {key!r}",
            exit_code=HardwareExitCode.PREFLIGHT_FAIL,
        )
        normalized[key] = _require_strict_int(
            cpu_features[key],
            f"cpu_features[{key}]",
            minimum=0,
            maximum=1,
            code="ERR_ISA_BAD_FLAG",
        )

    if enforce_x86_hierarchy:
        for ext in ("avx512bw", "avx512vl", "avx512vnni"):
            if normalized[ext] == 1:
                _require_guard(
                    normalized["avx512f"] == 1,
                    "ERR_ISA_HIERARCHY",
                    f"cpu_features[{ext}]=1 requires avx512f=1",
                    exit_code=HardwareExitCode.PREFLIGHT_FAIL,
                )
        if normalized["avx512f"] == 1:
            _require_guard(
                normalized["avx2"] == 1,
                "ERR_ISA_HIERARCHY",
                "cpu_features[avx512f]=1 requires avx2=1 on x86-64 hosts",
                exit_code=HardwareExitCode.PREFLIGHT_FAIL,
            )

    for req_key in require_features:
        _require_guard(
            req_key in normalized,
            "ERR_ISA_UNKNOWN_KEY",
            f"Unknown required ISA feature {req_key!r}",
            exit_code=HardwareExitCode.PREFLIGHT_FAIL,
        )
        _require_guard(
            normalized[req_key] == 1,
            "ERR_ISA_REQUIRED_MISSING",
            f"Required host SIMD feature {req_key!r} is unavailable (0)",
            exit_code=HardwareExitCode.PREFLIGHT_FAIL,
        )
    return normalized


def validate_isa_gated_metrics(
    cpu_features: Mapping[str, Any],
    metrics: Mapping[str, Any],
    feature_binding: Mapping[str, str],
    *,
    max_allowed_error: int | None = 0,
    enforce_x86_hierarchy: bool = True,
) -> dict[str, int]:
    """Enforce the -1 unexecuted ISA sentinel contract across SIMD parity/error metrics.

    Rules:
      - If bound ISA feature == 0 (unexecuted): metric MUST strictly equal -1.
        Reporting 0 on an unexecuted ISA fails closed with ERR_ISA_UNEXECUTED_ZERO_SPOOF.
      - If bound ISA feature == 1 (executed): metric MUST be >= 0 (never -1), and
        <= max_allowed_error when max_allowed_error is not None.
    """
    feats = validate_cpu_features(cpu_features, enforce_x86_hierarchy=enforce_x86_hierarchy)
    _require_guard(isinstance(metrics, Mapping), "ERR_ISA_METRICS_TYPE", "metrics must be a mapping")
    if max_allowed_error is not None:
        _require_strict_int(max_allowed_error, "max_allowed_error", minimum=0)

    validated: dict[str, int] = {}
    for metric_key, isa_key in feature_binding.items():
        _require_guard(
            isa_key in feats,
            "ERR_ISA_UNKNOWN_KEY",
            f"Metric {metric_key!r} binds unknown ISA key {isa_key!r}",
        )
        _require_guard(
            metric_key in metrics,
            "ERR_ISA_MISSING_METRIC",
            f"Missing ISA-gated metric {metric_key!r}",
        )
        val = _require_strict_int(
            metrics[metric_key],
            metric_key,
            minimum=ISA_METRIC_UNEXECUTED_SENTINEL,
            code="ERR_ISA_METRIC_TYPE",
        )
        if feats[isa_key] == 0:
            if val == 0:
                raise NvmlThreadGuardError(
                    "ERR_ISA_UNEXECUTED_ZERO_SPOOF",
                    f"Unexecuted ISA {isa_key}=0 reported spoofed 0 for {metric_key}; must be -1 sentinel",
                )
            _require_guard(
                val == ISA_METRIC_UNEXECUTED_SENTINEL,
                "ERR_ISA_UNEXECUTED_NON_SENTINEL",
                f"Unexecuted ISA {isa_key}=0 must report -1 sentinel for {metric_key}, got {val}",
            )
        else:
            _require_guard(
                val != ISA_METRIC_UNEXECUTED_SENTINEL,
                "ERR_ISA_EXECUTED_SENTINEL_LEAK",
                f"Executed ISA {isa_key}=1 leaked -1 unexecuted sentinel for {metric_key}",
            )
            if max_allowed_error is not None:
                _require_guard(
                    val <= max_allowed_error,
                    "ERR_ISA_PARITY_DRIFT",
                    f"Executed ISA {isa_key}=1 metric {metric_key}={val} exceeds max_allowed_error={max_allowed_error}",
                )
        validated[metric_key] = val
    return validated


def _require_isa_field_exact(
    telemetry: Mapping[str, Any],
    field: str,
    *,
    isa_enabled: int,
    expected_when_enabled: int,
    isa_name: str,
) -> int:
    _require_guard(field in telemetry, "ERR_U128_MISSING_FIELD", f"Missing u128 telemetry field {field!r}")
    val = _require_strict_int(telemetry[field], field, code="ERR_U128_BAD_TYPE")
    if isa_enabled == 0:
        if val == 0:
            raise NvmlThreadGuardError(
                "ERR_ISA_UNEXECUTED_ZERO_SPOOF",
                f"Unexecuted ISA {isa_name}=0 reported 0 for {field}; must be -1 sentinel",
            )
        _require_guard(
            val == ISA_METRIC_UNEXECUTED_SENTINEL,
            "ERR_ISA_UNEXECUTED_NON_SENTINEL",
            f"Unexecuted ISA {isa_name}=0 must report -1 sentinel for {field}, got {val}",
        )
        return val
    _require_guard(
        val != ISA_METRIC_UNEXECUTED_SENTINEL,
        "ERR_ISA_EXECUTED_SENTINEL_LEAK",
        f"Executed ISA {isa_name}=1 leaked -1 sentinel for {field}",
    )
    _require_guard(
        val == expected_when_enabled,
        "ERR_U128_CONTRACT_MISMATCH",
        f"{field}={val} != expected {expected_when_enabled} for enabled ISA {isa_name}",
    )
    return val


def validate_u128_overflow_telemetry(
    cpu_features: Mapping[str, Any],
    telemetry: Mapping[str, Any],
    *,
    require_features: Sequence[str] = (),
    enforce_x86_hierarchy: bool = True,
) -> dict[str, Any]:
    """Verify full cross-ISA u <= 128 vs u = 129 VPMADDUBSW overflow telemetry with -1 ISA sentinels."""
    feats = validate_cpu_features(
        cpu_features,
        require_features=require_features,
        enforce_x86_hierarchy=enforce_x86_hierarchy,
    )
    _require_guard(isinstance(telemetry, Mapping), "ERR_U128_SCHEMA", "telemetry must be a mapping")
    oracle = prove_maddubs_u128_ceiling_exact()

    # Scalar contract fields are always executed regardless of SIMD ISA.
    for key, exp in (
        ("u128_rc", MADDUBS_RC_OK),
        ("u128_scalar", oracle["u128_worst_neg"]),
        ("u129_guard_rc", MADDUBS_RC_U8_SAT_OVERFLOW),
        ("u129_scalar", oracle["u129_worst_neg_exact"]),
    ):
        _require_guard(key in telemetry, "ERR_U128_MISSING_FIELD", f"Missing scalar u128 field {key!r}")
        got = _require_strict_int(telemetry[key], key, code="ERR_U128_BAD_TYPE")
        _require_guard(
            got == exp,
            "ERR_U128_CONTRACT_MISMATCH",
            f"Scalar field {key}={got} != expected {exp}",
        )

    # AVX2 gated fields
    avx2_on = feats["avx2"]
    _require_isa_field_exact(
        telemetry, "u128_avx2", isa_enabled=avx2_on, expected_when_enabled=oracle["u128_worst_neg"], isa_name="avx2"
    )
    _require_isa_field_exact(
        telemetry,
        "u129_avx2_guarded_rc",
        isa_enabled=avx2_on,
        expected_when_enabled=MADDUBS_RC_U8_SAT_OVERFLOW,
        isa_name="avx2",
    )
    _require_isa_field_exact(
        telemetry,
        "u129_avx2_raw_maddubs",
        isa_enabled=avx2_on,
        expected_when_enabled=oracle["u129_worst_neg_sat"],
        isa_name="avx2",
    )
    _require_guard("full_u8_avx2_drift_vecs" in telemetry, "ERR_U128_MISSING_FIELD", "Missing full_u8_avx2_drift_vecs")
    avx2_drift = _require_strict_int(telemetry["full_u8_avx2_drift_vecs"], "full_u8_avx2_drift_vecs", code="ERR_U128_BAD_TYPE")
    if avx2_on == 0:
        if avx2_drift == 0:
            raise NvmlThreadGuardError(
                "ERR_ISA_UNEXECUTED_ZERO_SPOOF",
                "Unexecuted avx2=0 reported 0 for full_u8_avx2_drift_vecs; must be -1 sentinel",
            )
        _require_guard(
            avx2_drift == ISA_METRIC_UNEXECUTED_SENTINEL,
            "ERR_ISA_UNEXECUTED_NON_SENTINEL",
            f"Unexecuted avx2=0 must report -1 for full_u8_avx2_drift_vecs, got {avx2_drift}",
        )
    else:
        _require_guard(
            avx2_drift != ISA_METRIC_UNEXECUTED_SENTINEL,
            "ERR_ISA_EXECUTED_SENTINEL_LEAK",
            "Executed avx2=1 leaked -1 sentinel for full_u8_avx2_drift_vecs",
        )
        _require_guard(
            avx2_drift > 0,
            "ERR_U128_DRIFT_MISSING",
            f"Expected positive full_u8_avx2_drift_vecs on non-VNNI AVX2, got {avx2_drift}",
        )

    # AVX-512BW gated fields
    bw_on = feats["avx512bw"]
    _require_isa_field_exact(
        telemetry,
        "u128_avx512bw",
        isa_enabled=bw_on,
        expected_when_enabled=oracle["u128_worst_neg"],
        isa_name="avx512bw",
    )
    _require_isa_field_exact(
        telemetry,
        "u129_bw_guarded_rc",
        isa_enabled=bw_on,
        expected_when_enabled=MADDUBS_RC_U8_SAT_OVERFLOW,
        isa_name="avx512bw",
    )
    _require_isa_field_exact(
        telemetry,
        "u129_raw_maddubs",
        isa_enabled=bw_on,
        expected_when_enabled=oracle["u129_worst_neg_sat"],
        isa_name="avx512bw",
    )
    _require_guard("full_u8_bw_drift_vecs" in telemetry, "ERR_U128_MISSING_FIELD", "Missing full_u8_bw_drift_vecs")
    bw_drift = _require_strict_int(telemetry["full_u8_bw_drift_vecs"], "full_u8_bw_drift_vecs", code="ERR_U128_BAD_TYPE")
    if bw_on == 0:
        if bw_drift == 0:
            raise NvmlThreadGuardError(
                "ERR_ISA_UNEXECUTED_ZERO_SPOOF",
                "Unexecuted avx512bw=0 reported 0 for full_u8_bw_drift_vecs; must be -1 sentinel",
            )
        _require_guard(
            bw_drift == ISA_METRIC_UNEXECUTED_SENTINEL,
            "ERR_ISA_UNEXECUTED_NON_SENTINEL",
            f"Unexecuted avx512bw=0 must report -1 for full_u8_bw_drift_vecs, got {bw_drift}",
        )
    else:
        _require_guard(
            bw_drift != ISA_METRIC_UNEXECUTED_SENTINEL,
            "ERR_ISA_EXECUTED_SENTINEL_LEAK",
            "Executed avx512bw=1 leaked -1 sentinel for full_u8_bw_drift_vecs",
        )
        _require_guard(
            bw_drift > 0,
            "ERR_U128_DRIFT_MISSING",
            f"Expected positive full_u8_bw_drift_vecs on non-VNNI AVX-512BW, got {bw_drift}",
        )

    # AVX-512VNNI gated fields (exact 32-bit dot-product accumulation: zero saturation at u=129)
    vnni_on = feats["avx512vnni"]
    _require_isa_field_exact(
        telemetry,
        "u128_vnni",
        isa_enabled=vnni_on,
        expected_when_enabled=oracle["u128_worst_neg"],
        isa_name="avx512vnni",
    )
    _require_isa_field_exact(
        telemetry,
        "u129_vnni",
        isa_enabled=vnni_on,
        expected_when_enabled=oracle["u129_worst_neg_exact"],
        isa_name="avx512vnni",
    )
    _require_isa_field_exact(
        telemetry,
        "full_u8_vnni_drift_vecs",
        isa_enabled=vnni_on,
        expected_when_enabled=0,
        isa_name="avx512vnni",
    )

    executed_isas = [k for k in REQUIRED_ISA_FEATURE_KEYS if feats[k] == 1]
    unexecuted_isas = [k for k in REQUIRED_ISA_FEATURE_KEYS if feats[k] == 0]
    return {
        "schema": ISA_U128_CONTRACT_SCHEMA,
        "passed": True,
        "u_safe_max": oracle["u_safe_max"],
        "u129_saturation_drift": oracle["u129_saturation_drift"],
        "executed_isas": executed_isas,
        "unexecuted_isas": unexecuted_isas,
    }


# ---------------------------------------------------------------------------
# Deterministic CPU-Only Selftest & CLI
# ---------------------------------------------------------------------------

def run_nvml_thread_guard_selftest() -> dict[str, Any]:
    """Deterministic pure-CPU selftest (zero live NVML / hardware opens, R4 3-mode bit-identical)."""

    class _StubClock:
        def __init__(self, times: Sequence[float]) -> None:
            self._times = list(times)
            self._idx = 0

        def __call__(self) -> float:
            val = self._times[min(self._idx, len(self._times) - 1)]
            self._idx += 1
            return val

    class _MockNvmlBackend:
        def __init__(self) -> None:
            self.init_calls = 0
            self.open_calls = 0
            self.shutdown_calls = 0

        def init(self) -> None:
            self.init_calls += 1

        def open_device(self, device_index: int) -> None:
            _ = device_index
            self.open_calls += 1

        def poll_once(self) -> tuple[int | None, int | None, int | None]:
            return (75_000, 68, 0)

        def shutdown(self) -> None:
            self.shutdown_calls += 1

    # 1. Pre-exit summary refusal
    mon_pre = ThreadSafeNvmlMonitor(backend=_MockNvmlBackend(), clock_fn=_StubClock([10.0, 11.0]))
    neg_codes: list[str] = []
    try:
        mon_pre.summary(100)
        raise NvmlThreadGuardError("SELFTEST_FAIL", "Pre-exit summary unexpectedly succeeded")
    except NvmlThreadGuardError as exc:
        neg_codes.append(exc.code)

    # 2. Hung poll thread MUST NOT invoke nvmlShutdown() and MUST mark telemetry_complete=False
    hung_gate = threading.Event()
    hung_backend = _MockNvmlBackend()
    mon_hung = ThreadSafeNvmlMonitor(
        backend=hung_backend,
        clock_fn=_StubClock([11.0]),
        join_timeout_s=0.02,
        retry_join_cap_s=0.05,
    )
    mon_hung._nvml_inited = True
    mon_hung.t_start = 10.0
    mon_hung.samples_mw = [75_000] * 100
    mon_hung.temps_c = [68] * 100
    mon_hung._thread = threading.Thread(target=lambda: hung_gate.wait(timeout=2.0), daemon=True)
    mon_hung._thread.start()
    try:
        mon_hung.__exit__(None, None, None)
        _require_guard(hung_backend.shutdown_calls == 0, "SELFTEST_FAIL", "nvmlShutdown called while thread alive")
        hung_summary = mon_hung.summary(1000)
        _require_guard(hung_summary["telemetry_complete"] is False, "SELFTEST_FAIL", "Hung monitor must be incomplete")
        _require_guard(hung_summary["shutdown_deferred_thread_alive"] is True, "SELFTEST_FAIL", "Must mark shutdown deferred")
        try:
            validate_thread_safe_nvml_summary(hung_summary)
            raise NvmlThreadGuardError("SELFTEST_FAIL", "Validator accepted hung monitor summary")
        except NvmlThreadGuardError as exc:
            neg_codes.append(exc.code)
    finally:
        hung_gate.set()
        mon_hung._thread.join(timeout=1.0)

    # 3. Retry join recovers when a real thread exits during retry window -> nvmlShutdown called once & valid
    class _ReleaseOnFirstJoinThread(threading.Thread):
        def __init__(self, started_evt: threading.Event, release_evt: threading.Event) -> None:
            super().__init__(target=self._run, daemon=True)
            self._started_evt = started_evt
            self._release_evt = release_evt
            self._join_calls = 0

        def _run(self) -> None:
            self._started_evt.set()
            self._release_evt.wait(timeout=5.0)

        def join(self, timeout: float | None = None) -> None:
            self._join_calls += 1
            if self._join_calls == 1:
                super().join(timeout=timeout)
                self._release_evt.set()
            else:
                super().join(timeout=max(1.0, float(timeout or 0.0)))

    retry_started = threading.Event()
    retry_release = threading.Event()
    retry_backend = _MockNvmlBackend()
    mon_retry = ThreadSafeNvmlMonitor(
        backend=retry_backend,
        clock_fn=_StubClock([11.0]),
        join_timeout_s=0.01,
        retry_join_cap_s=0.50,
    )
    mon_retry._nvml_inited = True
    mon_retry.t_start = 10.0
    mon_retry.samples_mw = [75_000] * 100
    mon_retry.temps_c = [68] * 100
    mon_retry._thread = _ReleaseOnFirstJoinThread(retry_started, retry_release)
    mon_retry._thread.start()
    retry_started.wait(timeout=2.0)
    try:
        mon_retry.__exit__(None, None, None)
    finally:
        retry_release.set()
        if mon_retry._thread is not None:
            mon_retry._thread.join(timeout=1.0)
    _require_guard(retry_backend.shutdown_calls == 1, "SELFTEST_FAIL", "Retry join must complete nvmlShutdown once")
    retry_summary = mon_retry.summary(1000)
    _require_guard(retry_summary["join_attempts"] == 2, "SELFTEST_FAIL", "Expected exactly 2 join attempts on retry")
    validate_thread_safe_nvml_summary(retry_summary)

    # 4. ISA -1 sentinel + u <= 128 overflow contract (both full-ISA and AVX2-only hosts)
    u128_proof = prove_maddubs_u128_ceiling_exact()
    _require_guard(check_maddubs_u8_domain([0, 64, 128])["rc"] == MADDUBS_RC_OK, "SELFTEST_FAIL", "u=128 rejected")
    _require_guard(
        check_maddubs_u8_domain([0, 128, 129])["rc"] == MADDUBS_RC_U8_SAT_OVERFLOW,
        "SELFTEST_FAIL",
        "u=129 accepted",
    )

    avx2_only = {"avx2": 1, "avx512f": 0, "avx512bw": 0, "avx512vl": 0, "avx512vnni": 0}
    avx2_only_tel = {
        "u128_rc": 0,
        "u128_scalar": -32768,
        "u128_avx2": -32768,
        "u128_avx512bw": -1,
        "u128_vnni": -1,
        "u129_guard_rc": -2,
        "u129_avx2_guarded_rc": -2,
        "u129_bw_guarded_rc": -1,
        "u129_scalar": -33024,
        "u129_avx2_raw_maddubs": -32768,
        "u129_raw_maddubs": -1,
        "u129_vnni": -1,
        "full_u8_avx2_drift_vecs": 253,
        "full_u8_bw_drift_vecs": -1,
        "full_u8_vnni_drift_vecs": -1,
    }
    isa_res = validate_u128_overflow_telemetry(avx2_only, avx2_only_tel)

    # Negative control: spoofed 0 on unexecuted AVX-512BW MUST fail closed
    spoofed_metrics = {"avx2_max_abs_err": 0, "avx512bw_max_abs_err": 0}
    try:
        validate_isa_gated_metrics(
            avx2_only,
            spoofed_metrics,
            {"avx2_max_abs_err": "avx2", "avx512bw_max_abs_err": "avx512bw"},
        )
        raise NvmlThreadGuardError("SELFTEST_FAIL", "Spoofed 0 on unexecuted ISA unexpectedly passed")
    except NvmlThreadGuardError as exc:
        neg_codes.append(exc.code)

    out: dict[str, Any] = {
        "schema": NVML_THREAD_GUARD_SELFTEST_SCHEMA,
        "passed": True,
        "retry_summary_sha256": retry_summary["summary_sha256"],
        "hung_summary_sha256": hung_summary["summary_sha256"],
        "u_safe_max": u128_proof["u_safe_max"],
        "u129_saturation_drift": u128_proof["u129_saturation_drift"],
        "avx2_only_contract_passed": isa_res["passed"],
        "negative_controls": neg_codes,
    }
    out["selftest_sha256"] = canonical_guard_sha256(out, exclude_key="selftest_sha256")
    return out


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="SiliSense thread-safe NVML shutdown guard and ISA -1 sentinel / u<=128 verifier."
    )
    parser.add_argument("--self-test", action="store_true", help="Run deterministic pure-CPU selftest.")
    parser.add_argument("--json", action="store_true", help="Emit canonical JSON output.")
    _ = parser.parse_args(list(argv) if argv is not None else None)

    try:
        rep = run_nvml_thread_guard_selftest()
        sys.stdout.write(json.dumps(rep, sort_keys=True, ensure_ascii=True) + "\n")
        return 0
    except NvmlThreadGuardError as exc:
        sys.stderr.write(json.dumps({"passed": False, "code": exc.code, "message": exc.message}, sort_keys=True) + "\n")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
