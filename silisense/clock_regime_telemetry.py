#!/usr/bin/env python3
"""Read-only NVML clock-regime, P-state, throttle, Xid-79 & <=50us jitter telemetry.

Pure Python standard library (`ctypes` read-only bindings to `libnvidia-ml.so.1`
only when querying live NVML; zero CUDA allocations, zero PyTorch imports, zero
clock mutations, zero bare `assert`s, LF-only, R4-parity safe across `-I -B`,
`-I -O -B`, and `-I -B -W error`).
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Mapping, Sequence
import ctypes
from enum import Enum
from fractions import Fraction
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import time
from typing import Any, Protocol

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from silisense.airlock import validate_readonly_nvidia_smi_argv as _airlock_validate_smi_argv
from silisense.errors import HardwareExitCode, SiliSenseValueError
from silisense.nvml_profiler import (
    ENERGY_CONTROL_TAG,
    ENERGY_DISCLAIMER,
    NVML_CLOCK_GRAPHICS,
    NVML_CLOCK_MEM,
    NVML_CLOCK_SM,
    NVML_ERROR_INSUFFICIENT_SIZE,
    NVML_TEMPERATURE_GPU,
    NVML_THROTTLE_REASON_FLAGS,
    THROTTLE_ACTIVE_COMPUTE_MASK,
    THROTTLE_APPLICATIONS_CLOCKS_SETTING,
    THROTTLE_BOARD_LIMIT,
    THROTTLE_DISPLAY_CLOCK_SETTING,
    THROTTLE_GPU_IDLE,
    THROTTLE_HW_POWER_BRAKE_SLOWDOWN,
    THROTTLE_HW_SLOWDOWN,
    THROTTLE_HW_THERMAL_SLOWDOWN,
    THROTTLE_KNOWN_MASK,
    THROTTLE_NON_IDLE_MASK,
    THROTTLE_POWER_MASK,
    THROTTLE_RELIABILITY,
    THROTTLE_SW_POWER_CAP,
    THROTTLE_SW_THERMAL_SLOWDOWN,
    THROTTLE_SYNC_BOOST,
    THROTTLE_THERMAL_MASK,
    UINT64_LIMIT,
    CtypesNvmlBackend,
    NvmlExtendedBackend,
    NvmlProfilerError,
    NvmlSample,
    _NvmlPciInfoV3,
    _NvmlProcessInfoV2,
    decode_throttle_reasons as _nvml_decode_throttle_reasons,
    summarize_nvml_samples,
)


CLOCK_TELEMETRY_SCHEMA = "silisense.clock_regime.telemetry.v1"
CLOCK_STABILITY_SCHEMA = "silisense.clock_regime.stability.v1"
LIVE_NVML_SNAPSHOT_SCHEMA = "silisense.clock_regime.live_snapshot.v1"
JITTER_METER_SCHEMA = "silisense.clock_regime.hilo_jitter.v1"
SELFTEST_SCHEMA = "silisense.clock_regime.self_test.v1"

DEFAULT_SETTLE_S = 0.3
MAX_SETTLE_S = 10.0
DEFAULT_MAX_READ_SPAN_NS = 50_000
DEFAULT_MAX_RETRIES = 5
DEFAULT_THERMAL_CEILING_C = 85
DEFAULT_CLAMP_RATIO = Fraction(1, 2)
DEFAULT_BOOST_COLLAPSE_DROP = Fraction(1, 4)

COUNTER_36BIT_MASK = (1 << 36) - 1
UINT32_LIMIT = 1 << 32

BAR0_SIZE_BYTES = 16 * 1024 * 1024
NO_READ_WINDOW_START = 0x0098_8000
NO_READ_WINDOW_END = 0x0098_C000
PMC_BOOT_0_OFFSET = 0x0000_0000
PRI_ERROR_HIGH_MASK = 0xFFFF_0000
PRI_ERROR_PREFIX = 0xBAD0_0000
PRI_BUS_HANG_VALUE = 0xFFFF_FFFF

MAX_DECIMAL_UINT_DIGITS = 64
MAX_JITTER_SPAN_NS_LIMIT = 1_000_000_000
MAX_JITTER_RETRIES_LIMIT = 10_000

_PCI_BUS_RE = re.compile(r"^[0-9A-Fa-f]{4,8}:[0-9A-Fa-f]{2}:[0-9A-Fa-f]{2}\.[0-9A-Fa-f]$")
_UUID_RE = re.compile(r"^GPU-[0-9A-Fa-f-]+$", re.IGNORECASE)


class AccessKind(str, Enum):
    """Register access capability classification for BAR0 firewall checks."""

    READ_ONLY = "READ_ONLY"
    READ_WRITE = "READ_WRITE"
    WRITE_ONLY = "WRITE_ONLY"


class AtomicOutcomeKind(str, Enum):
    """Fail-closed atomic probe outcome taxonomy."""

    DONE = "DONE"
    REFUSED = "REFUSED"
    ROLLED_BACK = "ROLLED_BACK"
    UNKNOWN = "UNKNOWN"


class ClockRegimeError(SiliSenseValueError):
    """Fail-closed domain error with machine-readable code and exit taxonomy."""

    def __init__(
        self,
        code: str,
        message: str,
        *,
        exit_code: int = HardwareExitCode.SIGNAL_GATE_FAIL,
    ) -> None:
        super().__init__(str(code), str(message), exit_code=HardwareExitCode(int(exit_code)))


def _require(
    cond: bool,
    code: str,
    message: str,
    *,
    exit_code: int = HardwareExitCode.SIGNAL_GATE_FAIL,
) -> None:
    if not cond:
        raise ClockRegimeError(code, message, exit_code=exit_code)


def _require_int(val: Any, name: str, *, minimum: int = 0, maximum: int | None = None) -> int:
    _require(
        type(val) is int,
        "ERR_INVALID_ARG",
        f"{name} must be strict int (not {type(val).__name__})",
        exit_code=HardwareExitCode.PREFLIGHT_FAIL,
    )
    _require(
        val >= minimum,
        "ERR_OUT_OF_RANGE",
        f"{name} must be >= {minimum}, got {val}",
        exit_code=HardwareExitCode.PREFLIGHT_FAIL,
    )
    if maximum is not None:
        _require(
            val <= maximum,
            "ERR_OUT_OF_RANGE",
            f"{name} must be <= {maximum}, got {val}",
            exit_code=HardwareExitCode.PREFLIGHT_FAIL,
        )
    return val


def _require_float(
    val: Any,
    name: str,
    *,
    max_val: float | None = None,
) -> float:
    _require(
        type(val) in (int, float),
        "ERR_INVALID_ARG",
        f"{name} must be int or float (not {type(val).__name__})",
        exit_code=HardwareExitCode.PREFLIGHT_FAIL,
    )
    fval = float(val)
    _require(math.isfinite(fval), "ERR_NON_FINITE", f"{name} must be finite, got {val!r}")
    _require(fval >= 0.0, "ERR_NEGATIVE_VALUE", f"{name} must be >= 0, got {fval}")
    if max_val is not None:
        _require(
            fval <= max_val,
            "ERR_OUT_OF_RANGE",
            f"{name} must be <= {max_val}, got {fval}",
            exit_code=HardwareExitCode.PREFLIGHT_FAIL,
        )
    return fval


def canonical_json_bytes(obj: Any) -> bytes:
    """Serialize an object deterministically as canonical sorted ASCII JSON."""
    try:
        return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False).encode("ascii")
    except (TypeError, ValueError) as exc:
        raise ClockRegimeError("ERR_JSON_SERIALIZATION", f"Cannot serialize canonical JSON: {exc}") from exc


def canonical_sha256(payload: Mapping[str, Any], *, exclude_key: str = "summary_sha256") -> str:
    """Compute canonical SHA-256 hex digest of a mapping excluding `exclude_key`."""
    _require(isinstance(payload, Mapping), "ERR_INVALID_ARG", "payload must be a mapping")
    filtered = {k: v for k, v in payload.items() if k != exclude_key}
    return hashlib.sha256(canonical_json_bytes(filtered)).hexdigest()


def fmt_q(q: Fraction) -> str:
    """Format exact rational Fraction compactly (`n` or `n/d`)."""
    return str(q.numerator) if q.denominator == 1 else f"{q.numerator}/{q.denominator}"


def parse_decimal_uint(raw: str | int, name: str = "value") -> int:
    """Parse base-10 unsigned int (`10#` prefix safe; prevents octal `08`/`09` crashes)."""
    if type(raw) is int:
        _require(raw >= 0, "ERR_INVALID_DECIMAL", f"{name} must be >= 0, got {raw}")
        return raw
    _require(type(raw) is str, "ERR_INVALID_DECIMAL", f"{name} must be str or int")
    text = raw.strip()
    if text.startswith("10#"):
        text = text[3:]
    _require(
        bool(text) and len(text) <= MAX_DECIMAL_UINT_DIGITS and text.isascii() and text.isdigit(),
        "ERR_INVALID_DECIMAL",
        f"{name} is not a base-10 non-negative integer: {raw!r}",
    )
    return int(text, 10)


def decode_throttle_reasons(mask: int) -> tuple[str, ...]:
    """Decode 64-bit NVML `CurrentClocksThrottleReasons` mask losslessly."""
    try:
        return _nvml_decode_throttle_reasons(mask)
    except NvmlProfilerError as exc:
        code = "ERR_INVALID_ARG" if exc.code == "ERR_NVML_INVALID_ARG" else (
            "ERR_OUT_OF_RANGE" if exc.code == "ERR_NVML_OUT_OF_RANGE" else exc.code
        )
        raise ClockRegimeError(code, exc.message, exit_code=exc.exit_code) from exc


def validate_readonly_nvidia_smi_argv(argv: Sequence[str]) -> list[str]:
    """Fail-closed allowlist ensuring only read-only `nvidia-smi` queries may run."""
    try:
        return _airlock_validate_smi_argv(argv)
    except SiliSenseValueError as exc:
        raise ClockRegimeError(exc.code, exc.message, exit_code=exc.exit_code) from exc


class RegisterWindowFirewall:
    """Simulated BAR0 `NO_READ` multicast write-only firewall & `PMC_BOOT_0` bus canary."""

    @staticmethod
    def validate_read_access(
        offset: int,
        access: AccessKind = AccessKind.READ_ONLY,
        *,
        width_bytes: int = 4,
    ) -> None:
        _require(type(width_bytes) is int and width_bytes in (1, 2, 4, 8), "ERR_INVALID_ARG", "width_bytes must be 1, 2, 4, or 8")
        off = _require_int(offset, "offset", minimum=0, maximum=BAR0_SIZE_BYTES - width_bytes)
        align = width_bytes
        _require(off % align == 0, "ERR_REGISTER_UNALIGNED", f"register offset 0x{off:x} not {align}-byte aligned")
        _require(isinstance(access, AccessKind), "ERR_INVALID_ARG", "access must be AccessKind")
        _require(access != AccessKind.WRITE_ONLY, "ERR_REGISTER_NO_READ", f"write-only register read blocked at 0x{off:x}")
        _require(
            not (off < NO_READ_WINDOW_END and (off + width_bytes) > NO_READ_WINDOW_START),
            "ERR_REGISTER_NO_READ",
            f"NO_READ multicast window read blocked at 0x{off:x}",
        )

    @staticmethod
    def verify_pmc_boot_canary(observed: int, expected: int | None = None) -> int:
        val = _require_int(observed, "pmc_boot_0", minimum=0, maximum=UINT32_LIMIT - 1)
        _require(val != PRI_BUS_HANG_VALUE, "ERR_PRI_BUS_FAULT", "PRI bus hang sentinel 0xFFFFFFFF observed")
        _require(
            (val & PRI_ERROR_HIGH_MASK) != PRI_ERROR_PREFIX,
            "ERR_PRI_BUS_FAULT",
            f"PRI bus error sentinel 0x{val:08x} observed",
        )
        if expected is not None:
            exp = _require_int(expected, "expected_pmc_boot_0", minimum=0, maximum=UINT32_LIMIT - 1)
            _require(val == exp, "ERR_PRI_CANARY_MISMATCH", f"PMC_BOOT_0 mismatch: 0x{val:08x} != 0x{exp:08x}")
        return val


def _default_clock_ns() -> int:
    if hasattr(time, "clock_gettime_ns") and hasattr(time, "CLOCK_MONOTONIC"):
        return int(time.clock_gettime_ns(time.CLOCK_MONOTONIC))
    return int(time.perf_counter_ns())


class HiLoHiJitterMeter:
    """`<=50 us` monotonic `hi-lo-hi` jitter filter & 36-bit wrap-safe counter."""

    def __init__(
        self,
        max_read_span_ns: int = DEFAULT_MAX_READ_SPAN_NS,
        max_retries: int = DEFAULT_MAX_RETRIES,
        clock_ns_fn: Callable[[], int] | None = None,
    ) -> None:
        self.max_read_span_ns = _require_int(max_read_span_ns, "max_read_span_ns", minimum=1, maximum=MAX_JITTER_SPAN_NS_LIMIT)
        self.max_retries = _require_int(max_retries, "max_retries", minimum=1, maximum=MAX_JITTER_RETRIES_LIMIT)
        self._clock_ns_fn: Callable[[], int] = _default_clock_ns if clock_ns_fn is None else clock_ns_fn
        self.accepted_spans_ns: list[int] = []
        self.rejected_spans_ns: list[int] = []
        self.rollover_rejections: int = 0

    def evaluate_span(self, t_before_ns: int, t_after_ns: int) -> tuple[bool, int]:
        t0 = _require_int(t_before_ns, "t_before_ns", minimum=0)
        t1 = _require_int(t_after_ns, "t_after_ns", minimum=0)
        _require(t1 >= t0, "ERR_NON_MONOTONIC_CLOCK", f"monotonic clock regressed: {t1} < {t0}")
        span_ns = t1 - t0
        if span_ns <= self.max_read_span_ns:
            self.accepted_spans_ns.append(span_ns)
            return True, span_ns
        self.rejected_spans_ns.append(span_ns)
        return False, span_ns

    def accept_sample(self, t_before_ns: int, t_after_ns: int, payload: Any) -> tuple[bool, int, Any]:
        accepted, span_ns = self.evaluate_span(t_before_ns, t_after_ns)
        return accepted, span_ns, payload if accepted else None

    def read_bracketed(self, read_fn: Callable[[], Any]) -> tuple[Any, int]:
        last_span = 0
        for _ in range(self.max_retries):
            t0 = _require_int(self._clock_ns_fn(), "clock_t0_ns", minimum=0)
            value = read_fn()
            t1 = _require_int(self._clock_ns_fn(), "clock_t1_ns", minimum=0)
            ok, span_ns = self.evaluate_span(t0, t1)
            last_span = span_ns
            if ok:
                return value, span_ns
        raise ClockRegimeError(
            "ERR_JITTER_BUDGET_EXCEEDED",
            f"read span exceeded {self.max_read_span_ns} ns across {self.max_retries} attempts (last={last_span} ns)",
        )

    def read_split_counter_36bit(
        self,
        read_hi_fn: Callable[[], int],
        read_lo_fn: Callable[[], int],
    ) -> tuple[int, int]:
        last_span = 0
        saw_rollover = False
        saw_jitter = False
        for _ in range(self.max_retries):
            t0 = _require_int(self._clock_ns_fn(), "clock_t0_ns", minimum=0)
            hi_before = _require_int(read_hi_fn(), "hi_before", minimum=0, maximum=0xF)
            lo = _require_int(read_lo_fn(), "lo", minimum=0, maximum=UINT32_LIMIT - 1)
            hi_after = _require_int(read_hi_fn(), "hi_after", minimum=0, maximum=0xF)
            t1 = _require_int(self._clock_ns_fn(), "clock_t1_ns", minimum=0)
            _require(t1 >= t0, "ERR_NON_MONOTONIC_CLOCK", f"monotonic clock regressed: {t1} < {t0}")
            if hi_before != hi_after:
                saw_rollover = True
                self.rollover_rejections += 1
                span_ns = t1 - t0
                self.rejected_spans_ns.append(span_ns)
                last_span = span_ns
                continue
            ok, span_ns = self.evaluate_span(t0, t1)
            last_span = span_ns
            if ok:
                val = ((hi_after << 32) | lo) & COUNTER_36BIT_MASK
                return val, span_ns
            saw_jitter = True
        if saw_rollover and not saw_jitter:
            raise ClockRegimeError(
                "ERR_COUNTER_ROLLOVER_UNSTABLE",
                f"36-bit hi-lo-hi counter rolled over across all {self.max_retries} attempts",
            )
        raise ClockRegimeError(
            "ERR_JITTER_BUDGET_EXCEEDED",
            f"36-bit hi-lo-hi read span exceeded {self.max_read_span_ns} ns across {self.max_retries} attempts (last={last_span} ns)",
        )

    @staticmethod
    def wrap_delta_36bit(start_val: int, end_val: int) -> int:
        s = _require_int(start_val, "start_val", minimum=0, maximum=COUNTER_36BIT_MASK)
        e = _require_int(end_val, "end_val", minimum=0, maximum=COUNTER_36BIT_MASK)
        return (e - s) & COUNTER_36BIT_MASK

    def stats(self) -> dict[str, Any]:
        acc_n = len(self.accepted_spans_ns)
        rej_n = len(self.rejected_spans_ns)
        total_n = acc_n + rej_n
        ratio_q = Fraction(acc_n, total_n) if total_n > 0 else Fraction(0, 1)
        return {
            "schema": JITTER_METER_SCHEMA,
            "max_read_span_ns": self.max_read_span_ns,
            "max_retries": self.max_retries,
            "total_attempts": total_n,
            "accepted_count": acc_n,
            "rejected_count": rej_n,
            "rollover_rejections": self.rollover_rejections,
            "acceptance_ratio_q": fmt_q(ratio_q),
            "max_accepted_span_ns": max(self.accepted_spans_ns) if acc_n > 0 else 0,
            "max_rejected_span_ns": max(self.rejected_spans_ns) if rej_n > 0 else 0,
        }


class GpuIdentity:
    """Validated GPU hardware identity tuple (`index, uuid, name, pci_device_id, pci_bus_id`)."""

    def __init__(
        self,
        gpu_index: int,
        uuid: str,
        name: str,
        pci_device_id: str,
        pci_bus_id: str,
        status: str = "OK",
    ) -> None:
        self.gpu_index = _require_int(gpu_index, "gpu_index", minimum=0)
        _require(type(uuid) is str and bool(uuid.strip()), "ERR_GPU_IDENTITY", "uuid must be non-empty str")
        _require(type(name) is str and bool(name.strip()), "ERR_GPU_IDENTITY", "name must be non-empty str")
        _require(type(pci_device_id) is str and bool(pci_device_id.strip()), "ERR_GPU_IDENTITY", "pci_device_id must be non-empty str")
        _require(type(pci_bus_id) is str and bool(pci_bus_id.strip()), "ERR_GPU_IDENTITY", "pci_bus_id must be non-empty str")
        _require(status in ("OK", "GPU_IS_LOST"), "ERR_GPU_IDENTITY", f"invalid GPU status: {status!r}")
        if status == "OK":
            _require(_UUID_RE.match(uuid) is not None, "ERR_GPU_IDENTITY", f"invalid GPU UUID: {uuid!r}")
            _require(_PCI_BUS_RE.match(pci_bus_id) is not None, "ERR_GPU_IDENTITY", f"invalid PCI bus ID: {pci_bus_id!r}")
        self.uuid = uuid
        self.name = name
        self.pci_device_id = pci_device_id
        self.pci_bus_id = pci_bus_id
        self.status = status

    def to_dict(self) -> dict[str, Any]:
        return {
            "gpu_index": self.gpu_index,
            "uuid": self.uuid,
            "name": self.name,
            "pci_device_id": self.pci_device_id.lower(),
            "pci_bus_id": self.pci_bus_id.upper(),
            "status": self.status,
        }


class ReadOnlyNvmlBackend(NvmlExtendedBackend, Protocol):
    """Read-only NVML backend interface enabling offline deterministic testing."""

    def read_identity(self) -> GpuIdentity: ...


class CtypesReadOnlyNvmlBackend(CtypesNvmlBackend):
    """Strictly read-only ctypes binding to `libnvidia-ml.so.1` (zero mutation symbols)."""

    _error_cls = ClockRegimeError

    def open_device_by_pci_bus_id(self, pci_bus_id: str) -> None:
        _require(
            type(pci_bus_id) is str and _PCI_BUS_RE.match(pci_bus_id) is not None,
            "ERR_GPU_IDENTITY",
            f"invalid PCI bus ID: {pci_bus_id!r}",
            exit_code=HardwareExitCode.PREFLIGHT_FAIL,
        )
        super().open_device_by_pci_bus_id(pci_bus_id)

    def read_identity(self) -> GpuIdentity:
        self._require_open()
        uuid_buf = ctypes.create_string_buffer(96)
        name_buf = ctypes.create_string_buffer(96)
        pci = _NvmlPciInfoV3()

        rc_u = int(self._lib.nvmlDeviceGetUUID(self._dev, uuid_buf, 96)) if hasattr(self._lib, "nvmlDeviceGetUUID") else 1
        rc_n = int(self._lib.nvmlDeviceGetName(self._dev, name_buf, 96)) if hasattr(self._lib, "nvmlDeviceGetName") else 1
        rc_p = int(self._lib.nvmlDeviceGetPciInfo_v3(self._dev, ctypes.byref(pci))) if hasattr(self._lib, "nvmlDeviceGetPciInfo_v3") else 1

        _require(rc_u == 0, "ERR_NVML_IDENTITY_FAILED", f"nvmlDeviceGetUUID rc={rc_u}", exit_code=HardwareExitCode.INFRA_ERROR)
        _require(rc_n == 0, "ERR_NVML_IDENTITY_FAILED", f"nvmlDeviceGetName rc={rc_n}", exit_code=HardwareExitCode.INFRA_ERROR)
        _require(rc_p == 0, "ERR_NVML_IDENTITY_FAILED", f"nvmlDeviceGetPciInfo_v3 rc={rc_p}", exit_code=HardwareExitCode.INFRA_ERROR)

        try:
            uuid_str = uuid_buf.value.decode("ascii", errors="strict")
            name_str = name_buf.value.decode("utf-8", errors="strict")
            bus_str = pci.busId.decode("ascii", errors="strict").upper()
        except UnicodeDecodeError as exc:
            raise ClockRegimeError(
                "ERR_NVML_IDENTITY_FAILED",
                f"Invalid NVML identity encoding: {exc}",
                exit_code=HardwareExitCode.INFRA_ERROR,
            ) from exc

        return GpuIdentity(
            gpu_index=self._gpu_index,
            uuid=uuid_str,
            name=name_str,
            pci_device_id=f"0x{pci.pciDeviceId:08x}",
            pci_bus_id=bus_str,
            status="OK",
        )

    def read_compute_running_processes(self) -> list[tuple[int, int]]:
        self._require_open()
        fn = getattr(self._lib, "nvmlDeviceGetComputeRunningProcesses_v2", None)
        _require(
            fn is not None,
            "ERR_NVML_SYMBOL_MISSING",
            "Missing read-only symbol nvmlDeviceGetComputeRunningProcesses_v2",
            exit_code=HardwareExitCode.INFRA_ERROR,
        )
        cnt = ctypes.c_uint(0)
        rc = int(fn(self._dev, ctypes.byref(cnt), None))
        if rc == 0 and int(cnt.value) == 0:
            return []
        _require(
            rc in (0, NVML_ERROR_INSUFFICIENT_SIZE) and 0 < int(cnt.value) <= 4096,
            "ERR_NVML_COMPUTE_PROCS_FAILED",
            f"nvmlDeviceGetComputeRunningProcesses_v2 query failed rc={rc} cnt={cnt.value}",
            exit_code=HardwareExitCode.INFRA_ERROR,
        )
        buf = (_NvmlProcessInfoV2 * int(cnt.value))()
        rc2 = int(fn(self._dev, ctypes.byref(cnt), buf))
        _require(
            rc2 == 0,
            "ERR_NVML_COMPUTE_PROCS_FAILED",
            f"nvmlDeviceGetComputeRunningProcesses_v2 list failed rc={rc2}",
            exit_code=HardwareExitCode.INFRA_ERROR,
        )
        return [(int(buf[i].pid), int(buf[i].usedGpuMemory)) for i in range(int(cnt.value))]


def _has_boost_collapse(series: Sequence[int], drop_q: Fraction) -> bool:
    peak = 0
    threshold = Fraction(1, 1) - drop_q
    for val in series:
        if val <= 0:
            return False
        if peak > 0 and Fraction(val, peak) <= threshold:
            return True
        if val > peak:
            peak = val
    return False


def classify_benchmark_clock_regime(
    samples: Sequence[NvmlSample],
    *,
    thermal_ceiling_c: int = DEFAULT_THERMAL_CEILING_C,
    clamp_ratio: Fraction = DEFAULT_CLAMP_RATIO,
    boost_collapse_drop: Fraction = DEFAULT_BOOST_COLLAPSE_DROP,
) -> dict[str, Any]:
    """Classify GPU clock/throttle regime and detect `P0`-hidden-`-lgc` external clamps."""
    _require(
        isinstance(samples, Sequence) and not isinstance(samples, (str, bytes)),
        "ERR_INVALID_ARG",
        "samples must be a sequence",
    )
    _require(len(samples) >= 1, "ERR_EMPTY_SAMPLES", "at least 1 NvmlSample required")
    t_ceil = _require_int(thermal_ceiling_c, "thermal_ceiling_c", minimum=1)
    _require(isinstance(clamp_ratio, Fraction) and Fraction(0, 1) < clamp_ratio < Fraction(1, 1), "ERR_INVALID_ARG", "clamp_ratio must be Fraction in (0, 1)")
    _require(isinstance(boost_collapse_drop, Fraction) and Fraction(0, 1) < boost_collapse_drop < Fraction(1, 1), "ERR_INVALID_ARG", "boost_collapse_drop must be Fraction in (0, 1)")

    prev_ts = -1.0
    for idx, sample in enumerate(samples):
        _require(isinstance(sample, NvmlSample), "ERR_SAMPLE_TYPE", f"sample[{idx}] is not NvmlSample")
        if idx > 0:
            _require(
                sample.timestamp_s >= prev_ts,
                "ERR_NON_MONOTONIC_CLOCK",
                f"sample[{idx}] timestamp {sample.timestamp_s} < {prev_ts}",
            )
        prev_ts = sample.timestamp_s

    pstates = [s.pstate for s in samples if s.pstate >= 0]
    pstate_min = min(pstates) if pstates else -1
    pstate_max = max(pstates) if pstates else -1
    pstate_transitions = sum(1 for i in range(1, len(pstates)) if pstates[i] != pstates[i - 1])

    sm_clks = [s.sm_clock_mhz for s in samples if s.sm_clock_mhz > 0]
    gr_clks = [s.graphics_clock_mhz for s in samples if s.graphics_clock_mhz > 0]
    mem_clks = [s.mem_clock_mhz for s in samples if s.mem_clock_mhz > 0]
    eff_clks = [s.effective_clock_mhz for s in samples]
    max_sm_vals = [s.max_sm_clock_mhz for s in samples if s.max_sm_clock_mhz > 0]
    max_gr_vals = [s.max_graphics_clock_mhz for s in samples if s.max_graphics_clock_mhz > 0]
    ref_max_sm = max(max_sm_vals) if max_sm_vals else 0
    ref_max_gr = max(max_gr_vals) if max_gr_vals else 0

    missing_set: dict[str, None] = {}
    for s in samples:
        if s.pstate < 0:
            missing_set["pstate"] = None
        if s.sm_clock_mhz <= 0:
            missing_set["sm_clock_mhz"] = None
        if s.graphics_clock_mhz <= 0:
            missing_set["graphics_clock_mhz"] = None
        if s.max_sm_clock_mhz <= 0:
            missing_set["max_sm_clock_mhz"] = None
        if s.max_graphics_clock_mhz <= 0:
            missing_set["max_graphics_clock_mhz"] = None
        for mf in s.missing_fields:
            missing_set[mf] = None
        if not s.telemetry_complete and not s.missing_fields:
            missing_set["telemetry_incomplete"] = None
    missing_fields_list = list(missing_set.keys())
    telemetry_complete = len(missing_fields_list) == 0

    union_mask = 0
    active_throttle_n = 0
    idle_n = 0
    thermal_n = 0
    power_cap_n = 0
    app_clamp_n = 0
    silent_p0_clamp_n = 0
    other_or_unknown_throttle_n = 0
    suboptimal_pstate_n = 0
    domain_ratios: list[Fraction] = []

    for s in samples:
        m = s.throttle_reasons_mask
        union_mask |= m
        s_max_sm = s.max_sm_clock_mhz if s.max_sm_clock_mhz > 0 else ref_max_sm
        s_max_gr = s.max_graphics_clock_mhz if s.max_graphics_clock_mhz > 0 else ref_max_gr
        sm_ratio = Fraction(s.sm_clock_mhz, s_max_sm) if (s.sm_clock_mhz > 0 and s_max_sm > 0) else None
        gr_ratio = Fraction(s.graphics_clock_mhz, s_max_gr) if (s.graphics_clock_mhz > 0 and s_max_gr > 0) else None
        if sm_ratio is not None:
            domain_ratios.append(sm_ratio)
        if gr_ratio is not None:
            domain_ratios.append(gr_ratio)

        if (m & THROTTLE_NON_IDLE_MASK) != 0:
            active_throttle_n += 1
        if (m & THROTTLE_GPU_IDLE) != 0:
            idle_n += 1
        if (m & THROTTLE_THERMAL_MASK) != 0 or s.temp_c >= t_ceil:
            thermal_n += 1
        if (m & THROTTLE_POWER_MASK) != 0:
            power_cap_n += 1

        app_clamp_sample = False
        if s.pstate == 0:
            sm_sub_max = (s_max_sm == 0) or (s.sm_clock_mhz < s_max_sm)
            gr_sub_max = (s_max_gr == 0) or (s.graphics_clock_mhz < s_max_gr)
            if (m & THROTTLE_APPLICATIONS_CLOCKS_SETTING) != 0 and (sm_sub_max or gr_sub_max):
                app_clamp_n += 1
                app_clamp_sample = True
            elif (m & (THROTTLE_GPU_IDLE | THROTTLE_THERMAL_MASK | THROTTLE_POWER_MASK)) == 0 and (
                (sm_ratio is not None and sm_ratio < clamp_ratio)
                or (gr_ratio is not None and gr_ratio < clamp_ratio)
            ):
                silent_p0_clamp_n += 1
        elif s.pstate > 0 and (m & THROTTLE_GPU_IDLE) == 0:
            suboptimal_pstate_n += 1

        other_bits = m & ~(
            THROTTLE_GPU_IDLE
            | THROTTLE_THERMAL_MASK
            | THROTTLE_POWER_MASK
            | THROTTLE_APPLICATIONS_CLOCKS_SETTING
        )
        if other_bits != 0 or ((m & THROTTLE_APPLICATIONS_CLOCKS_SETTING) != 0 and not app_clamp_sample):
            other_or_unknown_throttle_n += 1

    n_total = len(samples)
    eff_min = min(eff_clks) if eff_clks else 0
    eff_max = max(eff_clks) if eff_clks else 0
    eff_mean = sum(eff_clks) / float(n_total)
    min_clock_ratio_q = min(domain_ratios) if domain_ratios else Fraction(0, 1)
    max_clock_ratio_q = max(domain_ratios) if domain_ratios else Fraction(0, 1)
    throttle_frac_q = Fraction(active_throttle_n, n_total)

    flags: list[str] = []
    if thermal_n > 0:
        flags.append("THERMAL_THROTTLE_DETECTED")
    if app_clamp_n > 0 or silent_p0_clamp_n > 0:
        flags.append("P0_HIDDEN_LGC_CLAMP")
    if power_cap_n > 0:
        flags.append("POWER_CAP_DETECTED")
    if other_or_unknown_throttle_n > 0:
        flags.append("THROTTLE_OR_UNKNOWN_REASON_DETECTED")
    if not telemetry_complete:
        flags.append("TELEMETRY_INCOMPLETE")
    if n_total < 2:
        flags.append("INSUFFICIENT_SAMPLES")
    if (
        telemetry_complete
        and n_total >= 2
        and (union_mask & THROTTLE_NON_IDLE_MASK) == 0
        and idle_n == 0
        and "P0_HIDDEN_LGC_CLAMP" not in flags
        and (
            _has_boost_collapse([s.sm_clock_mhz for s in samples], boost_collapse_drop)
            or _has_boost_collapse([s.graphics_clock_mhz for s in samples], boost_collapse_drop)
        )
    ):
        flags.append("DYNAMIC_BOOST_COLLAPSE")
    if telemetry_complete and 0 < idle_n < n_total:
        flags.append("MIXED_IDLE_ACTIVE")
    if telemetry_complete and idle_n == n_total and active_throttle_n == 0:
        flags.append("GPU_IDLE_STATE")
    if suboptimal_pstate_n > 0 and "GPU_IDLE_STATE" not in flags:
        flags.append("SUBOPTIMAL_PSTATE")

    if "THERMAL_THROTTLE_DETECTED" in flags:
        regime = "THERMAL_THROTTLED"
        regime_alias = "POWER_OR_THERMAL_THROTTLED"
    elif "P0_HIDDEN_LGC_CLAMP" in flags:
        regime = "EXTERNAL_CLOCK_CLAMP"
        regime_alias = "EXTERNALLY_CLOCK_CLAMPED_SUSPECT"
    elif "POWER_CAP_DETECTED" in flags:
        regime = "POWER_CAPPED"
        regime_alias = "POWER_OR_THERMAL_THROTTLED"
    elif "THROTTLE_OR_UNKNOWN_REASON_DETECTED" in flags:
        regime = "THROTTLED_OR_UNKNOWN_REASON"
        regime_alias = "THROTTLED_OR_UNKNOWN_REASON"
    elif "TELEMETRY_INCOMPLETE" in flags:
        regime = "TELEMETRY_INCOMPLETE"
        regime_alias = "INDETERMINATE"
    elif "DYNAMIC_BOOST_COLLAPSE" in flags:
        regime = "DYNAMIC_BOOST_COLLAPSE"
        regime_alias = "DYNAMIC_BOOST_COLLAPSE"
    elif "MIXED_IDLE_ACTIVE" in flags:
        regime = "MIXED_IDLE_ACTIVE"
        regime_alias = "UNSTABLE_IDLE_TRANSITION"
    elif "GPU_IDLE_STATE" in flags:
        regime = "IDLE_STATE"
        regime_alias = "GPU_IDLE_STATE"
    elif "SUBOPTIMAL_PSTATE" in flags:
        regime = "PSTATE_CAPPED"
        regime_alias = "EXTERNALLY_CLOCK_CLAMPED_SUSPECT"
    elif "INSUFFICIENT_SAMPLES" in flags:
        regime = "TELEMETRY_INCOMPLETE"
        regime_alias = "INDETERMINATE"
    else:
        regime = "NOMINAL_UNCLAMPED"
        regime_alias = "UNTHROTTLED_BOOST"

    return {
        "schema": CLOCK_TELEMETRY_SCHEMA,
        "benchmark_clock_regime": regime,
        "benchmark_clock_regime_alias": regime_alias,
        "is_benchmark_valid": regime == "NOMINAL_UNCLAMPED",
        "telemetry_complete": telemetry_complete,
        "missing_fields": missing_fields_list,
        "flags": flags,
        "sample_count": n_total,
        "pstate_min": pstate_min,
        "pstate_max": pstate_max,
        "pstate_transitions": pstate_transitions,
        "sm_clock_min_mhz": min(sm_clks) if sm_clks else 0,
        "sm_clock_max_mhz": max(sm_clks) if sm_clks else 0,
        "graphics_clock_min_mhz": min(gr_clks) if gr_clks else 0,
        "graphics_clock_max_mhz": max(gr_clks) if gr_clks else 0,
        "effective_clock_min_mhz": eff_min,
        "effective_clock_max_mhz": eff_max,
        "effective_clock_mean_mhz": round(eff_mean, 2),
        "clock_spread_mhz": eff_max - eff_min,
        "mem_clock_mean_mhz": round(sum(mem_clks) / float(len(mem_clks)), 2) if mem_clks else 0.0,
        "max_sm_clock_mhz": ref_max_sm,
        "max_graphics_clock_mhz": ref_max_gr,
        "min_clock_ratio_q": fmt_q(min_clock_ratio_q),
        "max_clock_ratio_q": fmt_q(max_clock_ratio_q),
        "throttle_active_fraction_q": fmt_q(throttle_frac_q),
        "throttle_active_fraction": round(float(throttle_frac_q), 6),
        "throttle_reasons_union_mask": union_mask,
        "throttle_reasons_union_hex": f"0x{union_mask:016x}",
        "throttle_reasons_decoded": list(decode_throttle_reasons(union_mask)),
    }


def _is_xid79_fallback_eligible(exc: ClockRegimeError) -> bool:
    if exc.code in ("ERR_NVML_HANDLE_FAILED", "ERR_NVML_IDENTITY_FAILED"):
        return True
    if exc.code == "ERR_NVIDIA_SMI_FAILED":
        low = exc.message.lower()
        return ("gpu is lost" in low) or ("xid" in low)
    return False


def resolve_gpu_target_with_xid79_fallback(
    *,
    target_index: int = 0,
    target_uuid: str | None = None,
    expected_name: str | None = None,
    expected_pci_device_id: str | None = None,
    direct_probe_fn: Callable[[int, str | None], GpuIdentity] | None = None,
    enumerate_all_fn: Callable[[], Sequence[GpuIdentity]] | None = None,
) -> dict[str, Any]:
    """Resolve GPU identity directly or via Xid-79 fallen-sibling `pci.bus_id` fallback."""
    idx = _require_int(target_index, "target_index", minimum=0)
    if target_uuid is not None:
        _require(
            type(target_uuid) is str and _UUID_RE.match(target_uuid) is not None,
            "ERR_GPU_IDENTITY",
            f"invalid target_uuid: {target_uuid!r}",
        )
    if expected_name is not None:
        _require(type(expected_name) is str and bool(expected_name.strip()), "ERR_INVALID_ARG", "expected_name must be non-empty str")
    if expected_pci_device_id is not None:
        _require(type(expected_pci_device_id) is str and bool(expected_pci_device_id.strip()), "ERR_INVALID_ARG", "expected_pci_device_id must be non-empty str")

    def _default_direct(g_idx: int, g_uuid: str | None) -> GpuIdentity:
        _ = g_uuid
        backend = CtypesReadOnlyNvmlBackend()
        backend.open_device(g_idx)
        try:
            return backend.read_identity()
        finally:
            backend.close_device()

    def _default_enum() -> list[GpuIdentity]:
        argv = validate_readonly_nvidia_smi_argv([
            "nvidia-smi",
            "--query-gpu=index,uuid,name,pci.device_id,pci.bus_id",
            "--format=csv,noheader",
        ])
        try:
            proc = subprocess.run(argv, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=10, check=False)
        except (FileNotFoundError, subprocess.TimeoutExpired, OSError) as exc:
            raise ClockRegimeError(
                "ERR_NVIDIA_SMI_FAILED",
                f"nvidia-smi enumeration failed: {exc}",
                exit_code=HardwareExitCode.INFRA_ERROR,
            ) from exc
        _require(proc.returncode == 0, "ERR_NVIDIA_SMI_FAILED", proc.stderr.strip() or "nvidia-smi enum failed")
        rows: list[GpuIdentity] = []
        for raw_ln in proc.stdout.splitlines():
            ln = raw_ln.strip()
            if not ln:
                continue
            parts = [p.strip() for p in ln.split(",")]
            _require(len(parts) >= 5, "ERR_NVIDIA_SMI_PARSE", f"unexpected enumeration row: {ln!r}")
            g_idx = parse_decimal_uint(parts[0], "gpu_index")
            if "[GPU is lost]" in ln:
                rows.append(GpuIdentity(g_idx, parts[1] or "LOST", parts[2] or "LOST", parts[3] or "LOST", parts[4] or "LOST", status="GPU_IS_LOST"))
            else:
                rows.append(GpuIdentity(g_idx, parts[1], parts[2], parts[3], parts[4], status="OK"))
        return rows

    probe_fn = _default_direct if direct_probe_fn is None else direct_probe_fn
    enum_fn = _default_enum if enumerate_all_fn is None else enumerate_all_fn

    direct_err: str | None = None
    try:
        ident = probe_fn(idx, target_uuid)
        _require(isinstance(ident, GpuIdentity), "ERR_GPU_IDENTITY", "direct_probe_fn must return GpuIdentity")
        if ident.status == "OK":
            if ident.gpu_index != idx:
                raise ClockRegimeError(
                    "ERR_GPU_INDEX_MISMATCH",
                    f"GPU index mismatch on DIRECT probe: expected {idx}, got {ident.gpu_index}",
                )
            if target_uuid is not None and ident.uuid.lower() != target_uuid.lower():
                raise ClockRegimeError(
                    "ERR_UUID_MISMATCH",
                    f"GPU UUID mismatch on index {idx}: expected {target_uuid}, got {ident.uuid}",
                )
            if expected_name is not None and ident.name != expected_name:
                raise ClockRegimeError(
                    "ERR_GPU_MODEL_MISMATCH",
                    f"GPU model mismatch: expected {expected_name!r}, got {ident.name!r}",
                )
            if expected_pci_device_id is not None and ident.pci_device_id.lower() != expected_pci_device_id.lower():
                raise ClockRegimeError(
                    "ERR_GPU_DEVICE_ID_MISMATCH",
                    f"PCI device mismatch: expected {expected_pci_device_id}, got {ident.pci_device_id}",
                )
            return {
                "resolved": True,
                "resolved_mode": "DIRECT",
                "read_only_only": True,
                "resolved_target": ident.pci_bus_id.upper(),
                "identity": ident.to_dict(),
                "fallen_siblings": [],
                "direct_error": None,
            }
        direct_err = "DIRECT_GPU_IS_LOST"
    except ClockRegimeError as exc:
        if not _is_xid79_fallback_eligible(exc):
            raise
        direct_err = f"{exc.code}: {exc.message}"

    _require(
        target_uuid is not None,
        "ERR_XID79_IDENTITY_REQUIRED",
        "Xid-79 fallback requires explicit target_uuid; cannot rebind by gpu_index alone",
    )
    try:
        all_rows = list(enum_fn())
    except TypeError as exc:
        raise ClockRegimeError("ERR_GPU_IDENTITY", f"enumerate_all_fn must return sequence of GpuIdentity: {exc}") from exc
    for row in all_rows:
        _require(isinstance(row, GpuIdentity), "ERR_GPU_IDENTITY", "enumerate_all_fn elements must be GpuIdentity")

    fallen = [r.to_dict() for r in all_rows if r.status != "OK"]
    healthy = [r for r in all_rows if r.status == "OK"]
    matches: list[GpuIdentity] = []
    for r in healthy:
        if r.uuid.lower() != target_uuid.lower():
            continue
        if expected_name is not None and r.name != expected_name:
            continue
        if expected_pci_device_id is not None and r.pci_device_id.lower() != expected_pci_device_id.lower():
            continue
        matches.append(r)

    _require(
        len(matches) != 0,
        "ERR_XID79_TARGET_LOST",
        f"GPU target index={idx} uuid={target_uuid} unavailable after Xid-79 fallback (fallen={len(fallen)})",
    )
    _require(
        len(matches) == 1,
        "ERR_XID79_AMBIGUOUS_MATCH",
        f"Expected unique GPU match during Xid-79 fallback, found {len(matches)}",
    )
    chosen = matches[0]
    return {
        "resolved": True,
        "resolved_mode": "XID79_PCI_BUS_ID_FALLBACK",
        "read_only_only": True,
        "resolved_target": chosen.pci_bus_id.upper(),
        "identity": chosen.to_dict(),
        "fallen_siblings": fallen,
        "direct_error": direct_err,
    }


def _verify_identity_match(observed: Any, expected: Mapping[str, Any], phase: str) -> None:
    _require(isinstance(observed, GpuIdentity), "ERR_GPU_IDENTITY", "read_identity must return GpuIdentity")
    _require(
        observed.gpu_index == expected["gpu_index"],
        "ERR_GPU_INDEX_MISMATCH",
        f"GPU index mismatch ({phase}): {expected['gpu_index']} -> {observed.gpu_index}",
    )
    _require(
        observed.uuid.lower() == expected["uuid"].lower(),
        "ERR_UUID_MISMATCH",
        f"GPU UUID mismatch ({phase}): {expected['uuid']} -> {observed.uuid}",
    )
    _require(
        observed.pci_bus_id.upper() == expected["pci_bus_id"].upper(),
        "ERR_PCI_BUS_MISMATCH",
        f"GPU PCI bus mismatch ({phase}): {expected['pci_bus_id']} -> {observed.pci_bus_id}",
    )


def _format_stability_status(stable: bool, regime: str) -> str:
    if stable:
        if regime == "NOMINAL_UNCLAMPED":
            return "STABLE_ACTIVE"
        if regime == "IDLE_STATE":
            return "STABLE_IDLE"
        return f"STABLE_{regime}"
    if regime == "MIXED_IDLE_ACTIVE":
        return "UNSTABLE_IDLE_TRANSITION"
    return f"UNSTABLE_{regime}"


def _rebind_backend_to_target(backend: ReadOnlyNvmlBackend, pci_bus_id: str, gpu_index: int) -> None:
    if hasattr(backend, "open_device_by_pci_bus_id"):
        backend.open_device_by_pci_bus_id(pci_bus_id)
    else:
        backend.open_device(gpu_index)


def probe_gpu_clock_stability(
    *,
    gpu_index: int = 0,
    settle_s: float = DEFAULT_SETTLE_S,
    expected_uuid: str | None = None,
    expected_pci_bus_id: str | None = None,
    expected_name: str | None = None,
    expected_pci_device_id: str | None = None,
    allow_idle: bool = False,
    require_unthrottled: bool = True,
    thermal_ceiling_c: int = DEFAULT_THERMAL_CEILING_C,
    max_clock_drift_mhz: int = 300,
    backend: ReadOnlyNvmlBackend | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
    direct_probe_fn: Callable[[int, str | None], GpuIdentity] | None = None,
    enumerate_all_fn: Callable[[], Sequence[GpuIdentity]] | None = None,
) -> dict[str, Any]:
    """Verify GPU identity, `SETTLE_S=0.3s` pre/post stability, & zero `-lgc`/thermal faults."""
    idx = _require_int(gpu_index, "gpu_index", minimum=0)
    eff_settle = _require_float(settle_s, "settle_s", max_val=MAX_SETTLE_S)
    t_ceil = _require_int(thermal_ceiling_c, "thermal_ceiling_c", minimum=1)
    max_drift = _require_int(max_clock_drift_mhz, "max_clock_drift_mhz", minimum=0)
    _require(type(allow_idle) is bool, "ERR_INVALID_ARG", "allow_idle must be bool")
    _require(type(require_unthrottled) is bool, "ERR_INVALID_ARG", "require_unthrottled must be bool")

    own_backend = backend is None
    eff_backend: ReadOnlyNvmlBackend = CtypesReadOnlyNvmlBackend() if backend is None else backend

    def _probe_via_backend(g_idx: int, g_uuid: str | None) -> GpuIdentity:
        _ = g_uuid
        if own_backend or not getattr(eff_backend, "_initialized", False):
            eff_backend.open_device(g_idx)
        return eff_backend.read_identity()

    try:
        id_res = resolve_gpu_target_with_xid79_fallback(
            target_index=idx,
            target_uuid=expected_uuid,
            expected_name=expected_name,
            expected_pci_device_id=expected_pci_device_id,
            direct_probe_fn=_probe_via_backend if direct_probe_fn is None else direct_probe_fn,
            enumerate_all_fn=enumerate_all_fn,
        )
        ident_pre = id_res["identity"]
        if expected_pci_bus_id is not None:
            _require(
                ident_pre["pci_bus_id"].upper() == expected_pci_bus_id.upper(),
                "ERR_PCI_BUS_MISMATCH",
                f"PCI bus mismatch: expected {expected_pci_bus_id.upper()}, got {ident_pre['pci_bus_id']}",
            )

        if id_res["resolved_mode"] == "XID79_PCI_BUS_ID_FALLBACK":
            _rebind_backend_to_target(eff_backend, id_res["resolved_target"], int(ident_pre["gpu_index"]))
            rebound_id = eff_backend.read_identity()
            _verify_identity_match(rebound_id, ident_pre, "fallback-rebind")
        elif not own_backend and not getattr(eff_backend, "_initialized", True):
            eff_backend.open_device(idx)

        s0 = eff_backend.read_extended_sample()
        _require(isinstance(s0, NvmlSample), "ERR_SAMPLE_TYPE", "read_extended_sample must return NvmlSample")
        if eff_settle > 0.0:
            sleep_fn(eff_settle)
        ident_post = eff_backend.read_identity()
        _verify_identity_match(ident_post, ident_pre, "mid-settle")
        s1 = eff_backend.read_extended_sample()
        _require(isinstance(s1, NvmlSample), "ERR_SAMPLE_TYPE", "read_extended_sample must return NvmlSample")
    finally:
        if own_backend:
            eff_backend.close_device()

    regime_info = classify_benchmark_clock_regime([s0, s1], thermal_ceiling_c=t_ceil)
    regime = regime_info["benchmark_clock_regime"]
    reasons: list[str] = list(regime_info["flags"])

    clock_drift = max(abs(s1.sm_clock_mhz - s0.sm_clock_mhz), abs(s1.graphics_clock_mhz - s0.graphics_clock_mhz))
    if clock_drift > max_drift:
        reasons.append("CLOCK_DRIFT_DURING_SETTLE")
    if s0.pstate >= 0 and s1.pstate >= 0 and s0.pstate != s1.pstate:
        reasons.append("PSTATE_TRANSITION_DURING_SETTLE")

    stable = True
    if regime in (
        "EXTERNAL_CLOCK_CLAMP",
        "THERMAL_THROTTLED",
        "DYNAMIC_BOOST_COLLAPSE",
        "MIXED_IDLE_ACTIVE",
        "PSTATE_CAPPED",
        "THROTTLED_OR_UNKNOWN_REASON",
        "TELEMETRY_INCOMPLETE",
    ):
        stable = False
    elif regime == "POWER_CAPPED" and require_unthrottled:
        stable = False
    elif regime == "IDLE_STATE" and not allow_idle:
        stable = False
        if "GPU_IDLE_NOT_ACTIVE" not in reasons:
            reasons.append("GPU_IDLE_NOT_ACTIVE")
    if "CLOCK_DRIFT_DURING_SETTLE" in reasons or "PSTATE_TRANSITION_DURING_SETTLE" in reasons:
        stable = False

    status = _format_stability_status(stable, regime)
    payload: dict[str, Any] = {
        "schema": CLOCK_STABILITY_SCHEMA,
        "stable": stable,
        "status": status,
        "settle_s": round(eff_settle, 6),
        "allow_idle": allow_idle,
        "require_unthrottled": require_unthrottled,
        "resolved_mode": id_res["resolved_mode"],
        "read_only_only": True,
        "identity": ident_pre,
        "fallen_siblings_count": len(id_res["fallen_siblings"]),
        "pre_sample": s0.to_dict(),
        "post_sample": s1.to_dict(),
        "clock_drift_mhz": clock_drift,
        "regime": regime_info,
        "reasons": reasons,
    }
    payload["summary_sha256"] = canonical_sha256(payload)
    return payload


def summarize_nvml_clock_samples(
    samples: Sequence[NvmlSample],
    *,
    total_tokens: int,
    wall_s: float | None = None,
    raw_e0_mj: int | None = None,
    raw_e1_mj: int | None = None,
    max_temp_c: float | None = None,
    require_positive_temp: bool = True,
) -> dict[str, Any]:
    """Summarize energy + P-state + graphics/mem/max-SM clocks + 64-bit throttle regime."""
    regime_info = classify_benchmark_clock_regime(samples)
    try:
        base = summarize_nvml_samples(
            samples,
            total_tokens=total_tokens,
            wall_s=wall_s,
            raw_e0_mj=raw_e0_mj,
            raw_e1_mj=raw_e1_mj,
            max_temp_c=max_temp_c,
            require_positive_temp=require_positive_temp,
        )
    except NvmlProfilerError as exc:
        code = "ERR_NON_POSITIVE" if exc.code == "ERR_NVML_NON_POSITIVE" else (
            "ERR_INVALID_ARG" if exc.code == "ERR_NVML_INVALID_ARG" else exc.code
        )
        raise ClockRegimeError(code, exc.message, exit_code=exc.exit_code) from exc

    payload: dict[str, Any] = dict(base)
    payload["schema"] = CLOCK_TELEMETRY_SCHEMA
    payload.update({
        "pstate_min": regime_info["pstate_min"],
        "pstate_max": regime_info["pstate_max"],
        "pstate_transitions": regime_info["pstate_transitions"],
        "sm_clock_min_mhz": regime_info["sm_clock_min_mhz"],
        "sm_clock_max_mhz": regime_info["sm_clock_max_mhz"],
        "graphics_clock_min_mhz": regime_info["graphics_clock_min_mhz"],
        "graphics_clock_max_mhz": regime_info["graphics_clock_max_mhz"],
        "mem_clock_mean_mhz": regime_info["mem_clock_mean_mhz"],
        "max_sm_clock_mhz": regime_info["max_sm_clock_mhz"],
        "max_graphics_clock_mhz": regime_info["max_graphics_clock_mhz"],
        "telemetry_complete": regime_info["telemetry_complete"],
        "missing_telemetry_fields": regime_info["missing_fields"],
        "throttle_active_fraction": regime_info["throttle_active_fraction"],
        "throttle_active_fraction_q": regime_info["throttle_active_fraction_q"],
        "throttle_reasons_union_mask": regime_info["throttle_reasons_union_mask"],
        "throttle_reasons_decoded": regime_info["throttle_reasons_decoded"],
        "benchmark_clock_regime": regime_info["benchmark_clock_regime"],
        "benchmark_clock_regime_alias": regime_info["benchmark_clock_regime_alias"],
        "clock_regime_flags": regime_info["flags"],
    })
    payload["summary_sha256"] = canonical_sha256(payload)
    return payload


def capture_live_readonly_nvml_snapshot(
    *,
    gpu_index: int = 0,
    settle_s: float = DEFAULT_SETTLE_S,
) -> dict[str, Any]:
    """Capture strictly read-only live NVML snapshot (`0` CUDA allocations, `0` mutations)."""
    idx = _require_int(gpu_index, "gpu_index", minimum=0)
    eff_settle = _require_float(settle_s, "settle_s", max_val=MAX_SETTLE_S)

    backend = CtypesReadOnlyNvmlBackend()
    nvml_spans_ns: list[int] = []
    backend.open_device(idx)
    try:
        identity = backend.read_identity()
        e0_mj = backend.read_total_energy_mj()
        t0 = _default_clock_ns()
        pre = backend.read_extended_sample(timestamp_s=0.0)
        t1 = _default_clock_ns()
        nvml_spans_ns.append(t1 - t0)
        if eff_settle > 0.0:
            time.sleep(eff_settle)
        identity_post = backend.read_identity()
        _require(
            identity_post.uuid.lower() == identity.uuid.lower(),
            "ERR_UUID_MISMATCH",
            f"GPU UUID swapped mid-settle: {identity.uuid} -> {identity_post.uuid}",
        )
        _require(
            identity_post.pci_bus_id.upper() == identity.pci_bus_id.upper(),
            "ERR_PCI_BUS_MISMATCH",
            f"GPU PCI bus swapped mid-settle: {identity.pci_bus_id} -> {identity_post.pci_bus_id}",
        )
        t2 = _default_clock_ns()
        post = backend.read_extended_sample(timestamp_s=eff_settle)
        t3 = _default_clock_ns()
        nvml_spans_ns.append(t3 - t2)
        e1_mj = backend.read_total_energy_mj()
        nvml_procs = backend.read_compute_running_processes()
    finally:
        backend.close_device()

    apps_argv = validate_readonly_nvidia_smi_argv([
        "nvidia-smi",
        f"--id={identity.pci_bus_id}",
        "--query-compute-apps=pid,process_name,used_memory",
        "--format=csv,noheader,nounits",
    ])
    try:
        apps_proc = subprocess.run(apps_argv, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=10, check=False)
    except (FileNotFoundError, subprocess.TimeoutExpired, OSError) as exc:
        raise ClockRegimeError(
            "ERR_NVIDIA_SMI_FAILED",
            f"nvidia-smi compute-apps query failed: {exc}",
            exit_code=HardwareExitCode.INFRA_ERROR,
        ) from exc
    _require(
        apps_proc.returncode == 0,
        "ERR_NVIDIA_SMI_FAILED",
        apps_proc.stderr.strip() or f"nvidia-smi compute-apps failed rc={apps_proc.returncode}",
        exit_code=HardwareExitCode.INFRA_ERROR,
    )
    compute_apps: list[str] = []
    parsed_smi_apps: list[tuple[int, int | None, str]] = []
    for raw_ln in apps_proc.stdout.splitlines():
        ln = raw_ln.strip()
        if not ln:
            continue
        parts = [p.strip() for p in ln.split(",")]
        _require(len(parts) >= 3, "ERR_NVIDIA_SMI_PARSE", f"unexpected compute-app row: {ln!r}")
        app_pid = parse_decimal_uint(parts[0], "compute_app_pid")
        raw_proc_name = ", ".join(parts[1:-1]).strip()
        raw_mem = parts[-1]
        used_mib: int | None = (
            parse_decimal_uint(raw_mem, "compute_app_used_memory_mib")
            if (raw_mem.isascii() and raw_mem.isdigit())
            else None
        )
        proc_label = os.path.basename(raw_proc_name) or raw_proc_name
        compute_apps.append(f"{app_pid}, {proc_label}, {raw_mem}")
        parsed_smi_apps.append((app_pid, used_mib, raw_mem))

    our_pid = os.getpid()
    nvml_our = [mem_bytes for pid, mem_bytes in nvml_procs if pid == our_pid]
    smi_our = [(used_mib, raw_mem) for pid, used_mib, raw_mem in parsed_smi_apps if pid == our_pid]
    for used_mib, raw_mem in smi_our:
        _require(
            used_mib is not None,
            "ERR_NVIDIA_SMI_PARSE",
            f"non-numeric used_memory for own PID {our_pid}: {raw_mem!r}",
        )
    for mem_bytes in nvml_our:
        _require(
            mem_bytes != UINT64_LIMIT - 1,
            "ERR_NVML_VRAM_UNAVAILABLE",
            f"NVML reported unavailable usedGpuMemory for own PID {our_pid}",
            exit_code=HardwareExitCode.INFRA_ERROR,
        )
    nvml_total_bytes = sum(nvml_our)
    nvml_mib = (nvml_total_bytes + (1024 * 1024) - 1) // (1024 * 1024) if nvml_total_bytes > 0 else 0
    smi_mib = sum(m for m, _raw in smi_our if m is not None)
    cuda_contexts_created = max(len(nvml_our), len(smi_our))
    vram_allocated_mib = max(nvml_mib, smi_mib)

    cpu_meter = HiLoHiJitterMeter(max_read_span_ns=DEFAULT_MAX_READ_SPAN_NS, max_retries=DEFAULT_MAX_RETRIES)
    seq_val = 0

    def _read_hi() -> int:
        return (seq_val >> 32) & 0xF

    def _read_lo() -> int:
        nonlocal seq_val
        seq_val += 1
        return seq_val & 0xFFFF_FFFF

    for _ in range(16):
        cpu_meter.read_split_counter_36bit(_read_hi, _read_lo)

    regime = classify_benchmark_clock_regime([pre, post])
    reg_name = str(regime["benchmark_clock_regime"])
    stability_status = _format_stability_status(reg_name in ("NOMINAL_UNCLAMPED", "IDLE_STATE"), reg_name)
    payload: dict[str, Any] = {
        "schema": LIVE_NVML_SNAPSHOT_SCHEMA,
        "readonly_verified": True,
        "cuda_contexts_created": cuda_contexts_created,
        "vram_allocated_mib": vram_allocated_mib,
        "compute_apps_observed": compute_apps,
        "settle_s": round(eff_settle, 6),
        "stability_status": stability_status,
        "identity": identity.to_dict(),
        "pre_sample": pre.to_dict(),
        "post_sample": post.to_dict(),
        "total_energy_e0_mj": e0_mj,
        "total_energy_e1_mj": e1_mj,
        "nvml_ioctl_spans_ns": nvml_spans_ns,
        "cpu_hilo_jitter_stats": cpu_meter.stats(),
        "regime": regime,
        "energy_power_status": ENERGY_CONTROL_TAG,
        "energy_disclaimer": ENERGY_DISCLAIMER,
    }
    payload["summary_sha256"] = canonical_sha256(payload)
    return payload


def run_selftest() -> dict[str, Any]:
    """Deterministic pure-CPU selftest covering R5 controls and invariants."""
    clamp_samples = [
        NvmlSample(0.0, 38.0, 48, sm_clock_mhz=135, pstate=0, graphics_clock_mhz=135, mem_clock_mhz=877, max_sm_clock_mhz=1380, max_graphics_clock_mhz=1380, throttle_reasons_mask=0x2),
        NvmlSample(0.3, 38.2, 48, sm_clock_mhz=135, pstate=0, graphics_clock_mhz=135, mem_clock_mhz=877, max_sm_clock_mhz=1380, max_graphics_clock_mhz=1380, throttle_reasons_mask=0x2),
    ]
    res_a = classify_benchmark_clock_regime(clamp_samples)

    therm_samples = [
        NvmlSample(0.0, 88.0, 87, sm_clock_mhz=1200, pstate=0, graphics_clock_mhz=1200, mem_clock_mhz=6001, max_sm_clock_mhz=2100, max_graphics_clock_mhz=2100, throttle_reasons_mask=THROTTLE_HW_THERMAL_SLOWDOWN),
        NvmlSample(0.3, 86.0, 88, sm_clock_mhz=1150, pstate=0, graphics_clock_mhz=1150, mem_clock_mhz=6001, max_sm_clock_mhz=2100, max_graphics_clock_mhz=2100, throttle_reasons_mask=THROTTLE_HW_THERMAL_SLOWDOWN),
    ]
    res_b = classify_benchmark_clock_regime(therm_samples)

    meter = HiLoHiJitterMeter(max_read_span_ns=50_000, max_retries=3)
    ok_fast, span_fast = meter.evaluate_span(1_000_000, 1_012_000)
    ok_slow, span_slow = meter.evaluate_span(2_000_000, 2_075_000)

    id_ok = GpuIdentity(0, "GPU-11111111-2222-3333-4444-555555555555", "NVIDIA GeForce RTX 3080", "0x249c10de", "00000000:01:00.0")
    id_lost = GpuIdentity(1, "LOST", "LOST", "LOST", "LOST", status="GPU_IS_LOST")

    def _raise_xid79(_idx: int, _uuid: str | None) -> GpuIdentity:
        raise ClockRegimeError("ERR_NVIDIA_SMI_FAILED", "rc=2 [GPU is lost]")

    res_d = resolve_gpu_target_with_xid79_fallback(
        target_index=0,
        target_uuid=id_ok.uuid,
        expected_pci_device_id="0x249c10de",
        direct_probe_fn=_raise_xid79,
        enumerate_all_fn=lambda: [id_ok, id_lost],
    )

    clean_samples = [
        NvmlSample(0.0, 82.0, 68, sm_clock_mhz=1815, pstate=0, graphics_clock_mhz=1815, mem_clock_mhz=6001, max_sm_clock_mhz=2100, max_graphics_clock_mhz=2100, throttle_reasons_mask=0),
        NvmlSample(0.3, 84.0, 69, sm_clock_mhz=1830, pstate=0, graphics_clock_mhz=1830, mem_clock_mhz=6001, max_sm_clock_mhz=2100, max_graphics_clock_mhz=2100, throttle_reasons_mask=0),
    ]
    res_e = classify_benchmark_clock_regime(clean_samples)

    all_passed = (
        res_a["benchmark_clock_regime"] == "EXTERNAL_CLOCK_CLAMP"
        and res_b["benchmark_clock_regime"] == "THERMAL_THROTTLED"
        and ok_fast
        and span_fast == 12_000
        and (not ok_slow)
        and span_slow == 75_000
        and res_d["resolved_mode"] == "XID79_PCI_BUS_ID_FALLBACK"
        and res_e["benchmark_clock_regime"] == "NOMINAL_UNCLAMPED"
    )
    out: dict[str, Any] = {
        "schema": SELFTEST_SCHEMA,
        "passed": all_passed,
        "regimes": {
            "a_clamp": res_a["benchmark_clock_regime"],
            "b_thermal": res_b["benchmark_clock_regime"],
            "d_xid79_mode": res_d["resolved_mode"],
            "e_clean": res_e["benchmark_clock_regime"],
        },
        "jitter_stats": meter.stats(),
    }
    out["summary_sha256"] = canonical_sha256(out)
    return out


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Read-only NVML clock regime & <=50us jitter telemetry.")
    mode = parser.add_mutually_exclusive_group(required=False)
    mode.add_argument("--self-test", action="store_true", help="Run deterministic CPU-only selftest.")
    mode.add_argument("--live-readonly", action="store_true", help="Capture strictly read-only live NVML snapshot.")
    parser.add_argument("--gpu-index", type=int, default=0, help="GPU index for --live-readonly (default: 0).")
    parser.add_argument("--settle-s", type=float, default=DEFAULT_SETTLE_S, help="Settle duration in seconds (default: 0.3).")
    parser.add_argument("--json", action="store_true", help="Emit canonical sorted JSON.")
    args = parser.parse_args(list(argv) if argv is not None else None)

    try:
        if args.live_readonly:
            rep = capture_live_readonly_nvml_snapshot(gpu_index=args.gpu_index, settle_s=args.settle_s)
        else:
            rep = run_selftest()
        sys.stdout.write(json.dumps(rep, sort_keys=True, separators=(",", ":"), ensure_ascii=True) + "\n")
        return 0
    except (ClockRegimeError, OSError) as exc:
        code = exc.code if isinstance(exc, ClockRegimeError) else "ERR_IO"
        sys.stderr.write(json.dumps({"passed": False, "error": code, "message": str(exc)}, sort_keys=True) + "\n")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
