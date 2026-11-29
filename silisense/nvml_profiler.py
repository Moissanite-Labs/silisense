#!/usr/bin/env python3
"""Fail-closed 100 Hz NVML 4-field energy & thermal profiler for SiliSense.

Computes trapezoidal energy integration across `(power_w, timestamp_s)` samples and
reports the canonical 4 energy fields (`nvml_avg_power_w`, `energy_j_per_tok`,
`energy_tok_per_j`, `energy_wh_run`) plus `peak_temp_c`, unconditionally tagged
with `UNCONTROLLED_LAPTOP_NOT_CLAIMED` and the mandatory uncontrolled-variables
energy disclaimer.

Pure Python stdlib (`ctypes` only when querying `libnvidia-ml.so.1` live),
zero bare `assert`s, LF-only, R4-parity safe across `-I -B`, `-I -O -B`, and
`-I -B -W error`.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Mapping, Sequence
import ctypes
from dataclasses import dataclass, replace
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


NVML_PROFILER_SCHEMA = "silisense.nvml.energy_profile.v1"
NVML_SELFTEST_SCHEMA = "silisense.nvml.self_test.v1"

ENERGY_CONTROL_TAG = "UNCONTROLLED_LAPTOP_NOT_CLAIMED"
ENERGY_DISCLAIMER = (
    "Energy readings are not guaranteed to be consistent due to uncontrollable variables "
    "(thermal state, ambient temperature, fan curve, and dynamic power limits)."
)
REQUIRED_NVML_ENERGY_FIELDS: tuple[str, ...] = (
    "nvml_avg_power_w",
    "energy_j_per_tok",
    "energy_tok_per_j",
    "energy_wh_run",
    "peak_temp_c",
)

NVML_TEMPERATURE_GPU = 0
_NVML_TEMPERATURE_GPU = NVML_TEMPERATURE_GPU
NVML_CLOCK_GRAPHICS = 0
_NVML_CLOCK_SM = 1
NVML_CLOCK_SM = _NVML_CLOCK_SM
NVML_CLOCK_MEM = 2
_MAX_SAMPLES_DEFAULT = 2_000_000
UINT64_LIMIT = 1 << 64
NVML_ERROR_INSUFFICIENT_SIZE = 7

THROTTLE_GPU_IDLE = 0x0000000000000001
THROTTLE_APPLICATIONS_CLOCKS_SETTING = 0x0000000000000002
THROTTLE_SW_POWER_CAP = 0x0000000000000004
THROTTLE_HW_SLOWDOWN = 0x0000000000000008
THROTTLE_SYNC_BOOST = 0x0000000000000010
THROTTLE_SW_THERMAL_SLOWDOWN = 0x0000000000000020
THROTTLE_HW_THERMAL_SLOWDOWN = 0x0000000000000040
THROTTLE_HW_POWER_BRAKE_SLOWDOWN = 0x0000000000000080
THROTTLE_DISPLAY_CLOCK_SETTING = 0x0000000000000100
THROTTLE_BOARD_LIMIT = 0x0000000000000200
THROTTLE_RELIABILITY = 0x0000000000000400

NVML_THROTTLE_REASON_FLAGS: tuple[tuple[int, str], ...] = (
    (THROTTLE_GPU_IDLE, "GPU_IDLE"),
    (THROTTLE_APPLICATIONS_CLOCKS_SETTING, "APPLICATIONS_CLOCKS_SETTING"),
    (THROTTLE_SW_POWER_CAP, "SW_POWER_CAP"),
    (THROTTLE_HW_SLOWDOWN, "HW_SLOWDOWN"),
    (THROTTLE_SYNC_BOOST, "SYNC_BOOST"),
    (THROTTLE_SW_THERMAL_SLOWDOWN, "SW_THERMAL_SLOWDOWN"),
    (THROTTLE_HW_THERMAL_SLOWDOWN, "HW_THERMAL_SLOWDOWN"),
    (THROTTLE_HW_POWER_BRAKE_SLOWDOWN, "HW_POWER_BRAKE_SLOWDOWN"),
    (THROTTLE_DISPLAY_CLOCK_SETTING, "DISPLAY_CLOCK_SETTING"),
    (THROTTLE_BOARD_LIMIT, "BOARD_LIMIT"),
    (THROTTLE_RELIABILITY, "RELIABILITY"),
)

THROTTLE_KNOWN_MASK = (
    THROTTLE_GPU_IDLE
    | THROTTLE_APPLICATIONS_CLOCKS_SETTING
    | THROTTLE_SW_POWER_CAP
    | THROTTLE_HW_SLOWDOWN
    | THROTTLE_SYNC_BOOST
    | THROTTLE_SW_THERMAL_SLOWDOWN
    | THROTTLE_HW_THERMAL_SLOWDOWN
    | THROTTLE_HW_POWER_BRAKE_SLOWDOWN
    | THROTTLE_DISPLAY_CLOCK_SETTING
    | THROTTLE_BOARD_LIMIT
    | THROTTLE_RELIABILITY
)
THROTTLE_THERMAL_MASK = (
    THROTTLE_HW_SLOWDOWN
    | THROTTLE_SW_THERMAL_SLOWDOWN
    | THROTTLE_HW_THERMAL_SLOWDOWN
)
THROTTLE_POWER_MASK = THROTTLE_SW_POWER_CAP | THROTTLE_HW_POWER_BRAKE_SLOWDOWN
THROTTLE_ACTIVE_COMPUTE_MASK = (
    THROTTLE_APPLICATIONS_CLOCKS_SETTING
    | THROTTLE_SW_POWER_CAP
    | THROTTLE_HW_SLOWDOWN
    | THROTTLE_SYNC_BOOST
    | THROTTLE_SW_THERMAL_SLOWDOWN
    | THROTTLE_HW_THERMAL_SLOWDOWN
    | THROTTLE_HW_POWER_BRAKE_SLOWDOWN
    | THROTTLE_DISPLAY_CLOCK_SETTING
    | THROTTLE_BOARD_LIMIT
    | THROTTLE_RELIABILITY
)
THROTTLE_NON_IDLE_MASK = (UINT64_LIMIT - 1) & ~THROTTLE_GPU_IDLE


class NvmlProfilerError(SiliSenseValueError):
    """Fail-closed NVML profiler error with stable machine-readable code."""

    def __init__(
        self,
        code: str,
        message: str,
        exit_code: HardwareExitCode = HardwareExitCode.INFRA_ERROR,
    ) -> None:
        super().__init__(code, message, exit_code=exit_code)


def _require_nvml(
    condition: bool,
    code: str,
    message: str,
    *,
    exit_code: HardwareExitCode = HardwareExitCode.INFRA_ERROR,
) -> None:
    if not condition:
        raise NvmlProfilerError(code, message, exit_code=exit_code)


def _require_nonbool_int(
    val: Any,
    name: str,
    *,
    minimum: int = 0,
    maximum: int | None = None,
) -> int:
    _require_nvml(
        type(val) is int,
        "ERR_NVML_INVALID_ARG",
        f"{name} must be strict int (not {type(val).__name__})",
        exit_code=HardwareExitCode.PREFLIGHT_FAIL,
    )
    _require_nvml(
        val >= minimum,
        "ERR_NVML_INVALID_ARG",
        f"{name} must be >= {minimum}, got {val}",
        exit_code=HardwareExitCode.PREFLIGHT_FAIL,
    )
    if maximum is not None:
        _require_nvml(
            val <= maximum,
            "ERR_NVML_OUT_OF_RANGE",
            f"{name} must be <= {maximum}, got {val}",
            exit_code=HardwareExitCode.PREFLIGHT_FAIL,
        )
    return val


def _require_finite_float(
    val: Any,
    name: str,
    *,
    allow_zero: bool = True,
    max_val: float | None = None,
) -> float:
    _require_nvml(
        type(val) in (int, float),
        "ERR_NVML_INVALID_ARG",
        f"{name} must be int or float (not {type(val).__name__})",
        exit_code=HardwareExitCode.PREFLIGHT_FAIL,
    )
    fval = float(val)
    _require_nvml(
        math.isfinite(fval),
        "ERR_NVML_NON_FINITE",
        f"{name} must be finite, got {val!r}",
        exit_code=HardwareExitCode.SIGNAL_GATE_FAIL,
    )
    if allow_zero:
        _require_nvml(
            fval >= 0.0,
            "ERR_NVML_NEGATIVE_VALUE",
            f"{name} must be >= 0, got {fval}",
            exit_code=HardwareExitCode.SIGNAL_GATE_FAIL,
        )
    else:
        _require_nvml(
            fval > 0.0,
            "ERR_NVML_NON_POSITIVE",
            f"{name} must be > 0, got {fval}",
            exit_code=HardwareExitCode.SIGNAL_GATE_FAIL,
        )
    if max_val is not None:
        _require_nvml(
            fval <= max_val,
            "ERR_NVML_OUT_OF_RANGE",
            f"{name} must be <= {max_val}, got {fval}",
            exit_code=HardwareExitCode.PREFLIGHT_FAIL,
        )
    return fval


def canonical_nvml_sha256(payload: Mapping[str, Any], *, exclude_key: str = "summary_sha256") -> str:
    """Compute canonical SHA-256 hex digest of an NVML energy payload."""
    filtered = {k: v for k, v in payload.items() if k != exclude_key}
    raw = json.dumps(filtered, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("ascii")
    return hashlib.sha256(raw).hexdigest()


def decode_throttle_reasons(mask: int) -> tuple[str, ...]:
    """Decode 64-bit NVML `CurrentClocksThrottleReasons` mask losslessly."""
    val = _require_nonbool_int(mask, "throttle_reasons_mask", minimum=0, maximum=UINT64_LIMIT - 1)
    names: list[str] = []
    for bit_mask, label in NVML_THROTTLE_REASON_FLAGS:
        if (val & bit_mask) != 0:
            names.append(label)
    unknown = val & ~THROTTLE_KNOWN_MASK
    if unknown != 0:
        for bit_idx in range(64):
            bit = 1 << bit_idx
            if (unknown & bit) != 0:
                names.append(f"UNKNOWN_BIT_{bit_idx}_0x{bit:x}")
    return tuple(names)


@dataclass(frozen=True)
class NvmlSample:
    """Single validated GPU power, thermal, clock, P-state, and throttle sample."""

    timestamp_s: float
    power_w: float
    temp_c: int
    sm_clock_mhz: int = 0
    pstate: int = -1
    graphics_clock_mhz: int = 0
    mem_clock_mhz: int = 0
    max_sm_clock_mhz: int = 0
    throttle_reasons_mask: int = 0
    max_graphics_clock_mhz: int = 0
    telemetry_complete: bool = True
    missing_fields: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _require_finite_float(self.timestamp_s, "timestamp_s", allow_zero=True)
        _require_finite_float(self.power_w, "power_w", allow_zero=True)
        _require_nonbool_int(self.temp_c, "temp_c", minimum=0)
        _require_nonbool_int(self.sm_clock_mhz, "sm_clock_mhz", minimum=0)
        _require_nonbool_int(self.pstate, "pstate", minimum=-1, maximum=15)
        _require_nonbool_int(self.graphics_clock_mhz, "graphics_clock_mhz", minimum=0)
        _require_nonbool_int(self.mem_clock_mhz, "mem_clock_mhz", minimum=0)
        _require_nonbool_int(self.max_sm_clock_mhz, "max_sm_clock_mhz", minimum=0)
        _require_nonbool_int(
            self.throttle_reasons_mask,
            "throttle_reasons_mask",
            minimum=0,
            maximum=UINT64_LIMIT - 1,
        )
        _require_nonbool_int(self.max_graphics_clock_mhz, "max_graphics_clock_mhz", minimum=0)
        _require_nvml(
            type(self.telemetry_complete) is bool,
            "ERR_NVML_INVALID_ARG",
            "telemetry_complete must be bool",
            exit_code=HardwareExitCode.PREFLIGHT_FAIL,
        )
        _require_nvml(
            isinstance(self.missing_fields, tuple)
            and all(type(fld) is str and bool(fld.strip()) for fld in self.missing_fields),
            "ERR_NVML_INVALID_ARG",
            "missing_fields must be tuple of non-empty strings",
            exit_code=HardwareExitCode.PREFLIGHT_FAIL,
        )
        _require_nvml(
            not (self.telemetry_complete and len(self.missing_fields) > 0),
            "ERR_NVML_INVALID_ARG",
            "telemetry_complete cannot be True when missing_fields is non-empty",
            exit_code=HardwareExitCode.PREFLIGHT_FAIL,
        )

    @property
    def effective_clock_mhz(self) -> int:
        if self.sm_clock_mhz > 0 and self.graphics_clock_mhz > 0:
            return min(self.sm_clock_mhz, self.graphics_clock_mhz)
        return self.sm_clock_mhz if self.sm_clock_mhz > 0 else self.graphics_clock_mhz

    @property
    def throttle_reasons_names(self) -> tuple[str, ...]:
        return decode_throttle_reasons(self.throttle_reasons_mask)

    def to_dict(self) -> dict[str, Any]:
        return {
            "timestamp_s": round(float(self.timestamp_s), 6),
            "power_w": round(float(self.power_w), 4),
            "temp_c": self.temp_c,
            "sm_clock_mhz": self.sm_clock_mhz,
            "pstate": self.pstate,
            "graphics_clock_mhz": self.graphics_clock_mhz,
            "mem_clock_mhz": self.mem_clock_mhz,
            "max_sm_clock_mhz": self.max_sm_clock_mhz,
            "max_graphics_clock_mhz": self.max_graphics_clock_mhz,
            "throttle_reasons_mask": self.throttle_reasons_mask,
            "throttle_reasons_hex": f"0x{self.throttle_reasons_mask:016x}",
            "throttle_reasons_names": list(self.throttle_reasons_names),
            "telemetry_complete": self.telemetry_complete,
            "missing_fields": list(self.missing_fields),
        }


class NvmlBackend(Protocol):
    """Abstract backend interface enabling offline deterministic testing."""

    def open_device(self, gpu_index: int) -> None: ...
    def read_sample(self) -> tuple[float, int, int]: ...
    def read_total_energy_mj(self) -> int | None: ...
    def close_device(self) -> None: ...


class NvmlExtendedBackend(NvmlBackend, Protocol):
    """Opt-in extended read-only NVML backend exposing clock domains, P-states, and throttles."""

    def read_extended_sample(self) -> NvmlSample: ...


class _NvmlPciInfoV3(ctypes.Structure):
    _fields_ = [
        ("busIdLegacy", ctypes.c_char * 16),
        ("domain", ctypes.c_uint),
        ("bus", ctypes.c_uint),
        ("device", ctypes.c_uint),
        ("pciDeviceId", ctypes.c_uint),
        ("pciSubSystemId", ctypes.c_uint),
        ("busId", ctypes.c_char * 32),
    ]


class _NvmlProcessInfoV2(ctypes.Structure):
    _fields_ = [
        ("pid", ctypes.c_uint),
        ("usedGpuMemory", ctypes.c_ulonglong),
        ("gpuInstanceId", ctypes.c_uint),
        ("computeInstanceId", ctypes.c_uint),
    ]


class CtypesNvmlBackend:
    """Strictly read-only ctypes binding to `libnvidia-ml.so.1` (zero mutation symbols)."""

    _error_cls: type[SiliSenseValueError] = NvmlProfilerError

    def __init__(self, library_name: str = "libnvidia-ml.so.1") -> None:
        self._library_name = str(library_name)
        self._lib: Any = None
        self._dev: ctypes.c_void_p | None = None
        self._gpu_index: int = 0
        self._initialized = False

    @classmethod
    def _raise_err(
        cls,
        code: str,
        message: str,
        *,
        exit_code: HardwareExitCode = HardwareExitCode.INFRA_ERROR,
    ) -> Any:
        raise cls._error_cls(code, message, exit_code=exit_code)

    @classmethod
    def _require_backend(
        cls,
        condition: bool,
        code: str,
        message: str,
        *,
        exit_code: HardwareExitCode = HardwareExitCode.INFRA_ERROR,
    ) -> None:
        if not condition:
            cls._raise_err(code, message, exit_code=exit_code)

    @staticmethod
    def _shutdown_quietly(lib: Any) -> None:
        try:
            lib.nvmlShutdown()
        except Exception:
            pass

    def _load_and_init_lib(self) -> Any:
        if self._initialized:
            self.close_device()
        try:
            lib = ctypes.CDLL(self._library_name)
        except OSError as exc:
            raise self._error_cls(
                "ERR_NVML_LIBRARY_LOAD",
                f"Cannot load {self._library_name}: {exc}",
                exit_code=HardwareExitCode.INFRA_ERROR,
            ) from exc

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
            lib.nvmlDeviceGetClockInfo.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_uint)]
            lib.nvmlDeviceGetClockInfo.restype = ctypes.c_int
            lib.nvmlDeviceGetTotalEnergyConsumption.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_ulonglong)]
            lib.nvmlDeviceGetTotalEnergyConsumption.restype = ctypes.c_int
        except AttributeError as exc:
            raise self._error_cls(
                "ERR_NVML_SYMBOL_MISSING",
                f"Missing NVML symbol: {exc}",
                exit_code=HardwareExitCode.INFRA_ERROR,
            ) from exc

        char_ptr = ctypes.POINTER(ctypes.c_char)
        for fn_name, argtypes in (
            ("nvmlDeviceGetPerformanceState", [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int)]),
            ("nvmlDeviceGetMaxClockInfo", [ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_uint)]),
            ("nvmlDeviceGetCurrentClocksThrottleReasons", [ctypes.c_void_p, ctypes.POINTER(ctypes.c_ulonglong)]),
            ("nvmlDeviceGetUUID", [ctypes.c_void_p, char_ptr, ctypes.c_uint]),
            ("nvmlDeviceGetName", [ctypes.c_void_p, char_ptr, ctypes.c_uint]),
            ("nvmlDeviceGetPciInfo_v3", [ctypes.c_void_p, ctypes.POINTER(_NvmlPciInfoV3)]),
            ("nvmlDeviceGetHandleByPciBusId_v2", [ctypes.c_char_p, ctypes.POINTER(ctypes.c_void_p)]),
            ("nvmlDeviceGetIndex", [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint)]),
            (
                "nvmlDeviceGetComputeRunningProcesses_v2",
                [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint), ctypes.POINTER(_NvmlProcessInfoV2)],
            ),
        ):
            fn = getattr(lib, fn_name, None)
            if fn is not None:
                fn.argtypes = argtypes
                fn.restype = ctypes.c_int

        rc_init = int(lib.nvmlInit_v2())
        self._require_backend(rc_init == 0, "ERR_NVML_INIT_FAILED", f"nvmlInit_v2 returned rc={rc_init}")
        return lib

    def open_device(self, gpu_index: int) -> None:
        self._require_backend(
            type(gpu_index) is int and gpu_index >= 0,
            "ERR_NVML_INVALID_ARG",
            f"gpu_index must be non-negative strict int, got {gpu_index!r}",
            exit_code=HardwareExitCode.PREFLIGHT_FAIL,
        )
        lib = self._load_and_init_lib()
        dev = ctypes.c_void_p()
        rc_handle = int(lib.nvmlDeviceGetHandleByIndex_v2(ctypes.c_uint(gpu_index), ctypes.byref(dev)))
        if rc_handle != 0:
            self._shutdown_quietly(lib)
            self._raise_err(
                "ERR_NVML_HANDLE_FAILED",
                f"nvmlDeviceGetHandleByIndex_v2({gpu_index}) returned rc={rc_handle}",
            )

        self._lib = lib
        self._dev = dev
        self._gpu_index = gpu_index
        self._initialized = True

    def open_device_by_pci_bus_id(self, pci_bus_id: str) -> None:
        self._require_backend(
            type(pci_bus_id) is str and bool(pci_bus_id.strip()),
            "ERR_NVML_INVALID_ARG",
            f"invalid PCI bus ID: {pci_bus_id!r}",
            exit_code=HardwareExitCode.PREFLIGHT_FAIL,
        )
        lib = self._load_and_init_lib()
        fn = getattr(lib, "nvmlDeviceGetHandleByPciBusId_v2", None)
        if fn is None:
            self._shutdown_quietly(lib)
            self._raise_err(
                "ERR_NVML_SYMBOL_MISSING",
                "Missing read-only symbol nvmlDeviceGetHandleByPciBusId_v2",
            )
        dev = ctypes.c_void_p()
        rc_handle = int(fn(pci_bus_id.encode("ascii"), ctypes.byref(dev)))
        if rc_handle != 0:
            self._shutdown_quietly(lib)
            self._raise_err(
                "ERR_NVML_HANDLE_FAILED",
                f"nvmlDeviceGetHandleByPciBusId_v2({pci_bus_id}) returned rc={rc_handle}",
            )
        idx = 0
        fn_idx = getattr(lib, "nvmlDeviceGetIndex", None)
        if fn_idx is not None:
            c_idx = ctypes.c_uint(0)
            if int(fn_idx(dev, ctypes.byref(c_idx))) == 0:
                idx = int(c_idx.value)
        self._lib = lib
        self._dev = dev
        self._gpu_index = idx
        self._initialized = True

    def _require_open(self) -> None:
        self._require_backend(
            self._initialized and self._lib is not None and self._dev is not None,
            "ERR_NVML_NOT_OPEN",
            "NVML device is not open",
        )

    def read_sample(self) -> tuple[float, int, int]:
        self._require_open()
        mw = ctypes.c_uint(0)
        temp = ctypes.c_uint(0)
        clk = ctypes.c_uint(0)
        rc_p = int(self._lib.nvmlDeviceGetPowerUsage(self._dev, ctypes.byref(mw)))
        self._require_backend(rc_p == 0, "ERR_NVML_POWER_READ_FAILED", f"nvmlDeviceGetPowerUsage returned rc={rc_p}")
        rc_t = int(self._lib.nvmlDeviceGetTemperature(self._dev, _NVML_TEMPERATURE_GPU, ctypes.byref(temp)))
        self._require_backend(rc_t == 0, "ERR_NVML_TEMP_READ_FAILED", f"nvmlDeviceGetTemperature returned rc={rc_t}")
        rc_c = int(self._lib.nvmlDeviceGetClockInfo(self._dev, _NVML_CLOCK_SM, ctypes.byref(clk)))
        sm_mhz = int(clk.value) if rc_c == 0 else 0
        return float(mw.value) / 1000.0, int(temp.value), sm_mhz

    def read_extended_sample(self, *, timestamp_s: float | None = None) -> NvmlSample:
        self._require_open()
        mw = ctypes.c_uint(0)
        temp = ctypes.c_uint(0)
        rc_p = int(self._lib.nvmlDeviceGetPowerUsage(self._dev, ctypes.byref(mw)))
        self._require_backend(rc_p == 0, "ERR_NVML_POWER_READ_FAILED", f"nvmlDeviceGetPowerUsage returned rc={rc_p}")
        rc_t = int(self._lib.nvmlDeviceGetTemperature(self._dev, _NVML_TEMPERATURE_GPU, ctypes.byref(temp)))
        self._require_backend(rc_t == 0, "ERR_NVML_TEMP_READ_FAILED", f"nvmlDeviceGetTemperature returned rc={rc_t}")

        clk_gr = ctypes.c_uint(0)
        clk_sm = ctypes.c_uint(0)
        clk_mem = ctypes.c_uint(0)
        max_sm = ctypes.c_uint(0)
        max_gr = ctypes.c_uint(0)
        pstate = ctypes.c_int(-1)
        throttle_mask = ctypes.c_ulonglong(0)

        rc_cg = int(self._lib.nvmlDeviceGetClockInfo(self._dev, NVML_CLOCK_GRAPHICS, ctypes.byref(clk_gr)))
        rc_cs = int(self._lib.nvmlDeviceGetClockInfo(self._dev, _NVML_CLOCK_SM, ctypes.byref(clk_sm)))
        rc_cm = int(self._lib.nvmlDeviceGetClockInfo(self._dev, NVML_CLOCK_MEM, ctypes.byref(clk_mem)))

        rc_ms = 1
        rc_mg = 1
        if hasattr(self._lib, "nvmlDeviceGetMaxClockInfo"):
            rc_ms = int(self._lib.nvmlDeviceGetMaxClockInfo(self._dev, _NVML_CLOCK_SM, ctypes.byref(max_sm)))
            rc_mg = int(self._lib.nvmlDeviceGetMaxClockInfo(self._dev, NVML_CLOCK_GRAPHICS, ctypes.byref(max_gr)))
        rc_ps = 1
        if hasattr(self._lib, "nvmlDeviceGetPerformanceState"):
            rc_ps = int(self._lib.nvmlDeviceGetPerformanceState(self._dev, ctypes.byref(pstate)))
        rc_tr = 1
        if hasattr(self._lib, "nvmlDeviceGetCurrentClocksThrottleReasons"):
            rc_tr = int(self._lib.nvmlDeviceGetCurrentClocksThrottleReasons(self._dev, ctypes.byref(throttle_mask)))

        missing: list[str] = []
        sm_val = int(clk_sm.value) if rc_cs == 0 else 0
        if rc_cs != 0 or sm_val <= 0:
            missing.append("sm_clock_mhz")
            sm_val = 0
        gr_val = int(clk_gr.value) if rc_cg == 0 else 0
        if rc_cg != 0 or gr_val <= 0:
            missing.append("graphics_clock_mhz")
            gr_val = 0
        mem_val = int(clk_mem.value) if rc_cm == 0 else 0
        if rc_cm != 0 or mem_val <= 0:
            missing.append("mem_clock_mhz")
            mem_val = 0
        max_sm_val = int(max_sm.value) if rc_ms == 0 else 0
        if rc_ms != 0 or max_sm_val <= 0:
            missing.append("max_sm_clock_mhz")
            max_sm_val = 0
        max_gr_val = int(max_gr.value) if rc_mg == 0 else 0
        if rc_mg != 0 or max_gr_val <= 0:
            missing.append("max_graphics_clock_mhz")
            max_gr_val = 0
        pstate_val = int(pstate.value) if rc_ps == 0 else -1
        if rc_ps != 0 or pstate_val < 0:
            missing.append("pstate")
            pstate_val = -1
        if rc_tr != 0:
            missing.append("throttle_reasons_mask")

        ts = float(time.perf_counter()) if timestamp_s is None else timestamp_s
        return NvmlSample(
            timestamp_s=ts,
            power_w=float(mw.value) / 1000.0,
            temp_c=int(temp.value),
            sm_clock_mhz=sm_val,
            pstate=pstate_val,
            graphics_clock_mhz=gr_val,
            mem_clock_mhz=mem_val,
            max_sm_clock_mhz=max_sm_val,
            throttle_reasons_mask=int(throttle_mask.value) if rc_tr == 0 else 0,
            max_graphics_clock_mhz=max_gr_val,
            telemetry_complete=(len(missing) == 0),
            missing_fields=tuple(missing),
        )

    def read_total_energy_mj(self) -> int | None:
        if not self._initialized or self._lib is None or self._dev is None:
            return None
        mj = ctypes.c_ulonglong(0)
        rc = int(self._lib.nvmlDeviceGetTotalEnergyConsumption(self._dev, ctypes.byref(mj)))
        if rc != 0:
            return None
        return int(mj.value)

    def close_device(self) -> None:
        if self._initialized and self._lib is not None:
            try:
                self._lib.nvmlShutdown()
            finally:
                self._initialized = False
                self._dev = None
                self._lib = None
                self._gpu_index = 0


def summarize_nvml_samples(
    samples: Sequence[NvmlSample],
    *,
    total_tokens: int,
    wall_s: float | None = None,
    raw_e0_mj: int | None = None,
    raw_e1_mj: int | None = None,
    max_temp_c: float | None = None,
    require_positive_temp: bool = True,
) -> dict[str, Any]:
    """Integrate `(timestamp_s, power_w)` via trapezoid rule and validate all 4 energy + thermal fields."""
    tok_n = _require_nonbool_int(total_tokens, "total_tokens", minimum=1)
    _require_nvml(
        len(samples) >= 2,
        "ERR_NVML_INSUFFICIENT_SAMPLES",
        f"Need >= 2 NVML samples for trapezoidal integration, got {len(samples)}",
        exit_code=HardwareExitCode.SIGNAL_GATE_FAIL,
    )
    if max_temp_c is not None:
        max_temp_limit = _require_finite_float(max_temp_c, "max_temp_c", allow_zero=False)
    else:
        max_temp_limit = None

    validated: list[NvmlSample] = []
    for idx, s in enumerate(samples):
        _require_nvml(
            isinstance(s, NvmlSample),
            "ERR_NVML_SAMPLE_TYPE",
            f"Sample {idx} must be NvmlSample, got {type(s).__name__}",
        )
        if idx > 0:
            _require_nvml(
                s.timestamp_s >= validated[-1].timestamp_s,
                "ERR_NVML_NON_MONOTONIC_CLOCK",
                f"Sample {idx} timestamp {s.timestamp_s} < previous {validated[-1].timestamp_s}",
                exit_code=HardwareExitCode.SIGNAL_GATE_FAIL,
            )
        validated.append(s)

    span_s = validated[-1].timestamp_s - validated[0].timestamp_s
    eff_wall_s = span_s if wall_s is None else _require_finite_float(wall_s, "wall_s", allow_zero=False)
    _require_nvml(
        eff_wall_s > 0.0,
        "ERR_NVML_ZERO_DURATION",
        f"Integration window duration must be > 0, got {eff_wall_s}",
        exit_code=HardwareExitCode.SIGNAL_GATE_FAIL,
    )

    tot_j = 0.0
    for idx in range(1, len(validated)):
        prev = validated[idx - 1]
        cur = validated[idx]
        dt = cur.timestamp_s - prev.timestamp_s
        tot_j += 0.5 * (prev.power_w + cur.power_w) * dt

    _require_nvml(
        math.isfinite(tot_j) and tot_j > 0.0,
        "ERR_NVML_ZERO_ENERGY",
        f"Integrated NVML energy must be finite and > 0 J, got {tot_j!r}",
        exit_code=HardwareExitCode.SIGNAL_GATE_FAIL,
    )

    powers = [s.power_w for s in validated]
    temps = [s.temp_c for s in validated if s.temp_c > 0]
    if require_positive_temp:
        _require_nvml(
            bool(temps),
            "ERR_NVML_MISSING_THERMAL",
            "Thermal telemetry missing (no positive GPU temperature samples recorded)",
            exit_code=HardwareExitCode.SIGNAL_GATE_FAIL,
        )
    peak_c = max(temps) if temps else 0
    if max_temp_limit is not None and float(peak_c) > max_temp_limit:
        raise NvmlProfilerError(
            "ERR_NVML_THERMAL_LIMIT",
            f"Peak GPU temperature {peak_c} C exceeded limit {max_temp_limit:.1f} C",
            exit_code=HardwareExitCode.THERMAL_STOP,
        )

    clks = [s.sm_clock_mhz for s in validated if s.sm_clock_mhz > 0]
    tok_f = float(tok_n)
    avg_w = tot_j / eff_wall_s
    raw_j: float | None = None
    if raw_e0_mj is not None and raw_e1_mj is not None:
        e0 = _require_nonbool_int(raw_e0_mj, "raw_e0_mj", minimum=0)
        e1 = _require_nonbool_int(raw_e1_mj, "raw_e1_mj", minimum=0)
        _require_nvml(
            e1 >= e0,
            "ERR_NVML_COUNTER_REGRESSION",
            f"Total energy counter regressed: {e1} mJ < {e0} mJ",
            exit_code=HardwareExitCode.SIGNAL_GATE_FAIL,
        )
        raw_j = float(e1 - e0) / 1000.0

    payload: dict[str, Any] = {
        "schema": NVML_PROFILER_SCHEMA,
        "nvml_ok": True,
        "nvml_available": True,
        "nvml_samples": len(validated),
        "wall_s": round(eff_wall_s, 6),
        "total_tokens": tok_n,
        "tok_per_s": round(tok_f / eff_wall_s, 4),
        "ms_per_tok": round((eff_wall_s * 1000.0) / tok_f, 4),
        "nvml_avg_power_w": round(avg_w, 4),
        "nvml_peak_power_w": round(max(powers), 4),
        "energy_j": round(tot_j, 6),
        "total_j": round(tot_j, 6),
        "energy_wh_run": round(tot_j / 3600.0, 6),
        "energy_j_per_tok": round(tot_j / tok_f, 6),
        "energy_tok_per_j": round(tok_f / tot_j, 4),
        "start_temp_c": temps[0] if temps else 0,
        "peak_temp_c": peak_c,
        "end_temp_c": temps[-1] if temps else 0,
        "mean_sm_mhz": round(sum(clks) / float(len(clks)), 1) if clks else 0.0,
        "raw_counter_total_j": round(raw_j, 6) if raw_j is not None else None,
        "energy_power_status": ENERGY_CONTROL_TAG,
        "energy_disclaimer": ENERGY_DISCLAIMER,
    }
    payload["summary_sha256"] = canonical_nvml_sha256(payload)
    return payload


def validate_nvml_energy_report(
    report: Mapping[str, Any],
    *,
    require_positive_temp: bool = True,
    verify_sha256: bool = True,
) -> Mapping[str, Any]:
    """Fail-closed verifier for NVML 4-field energy, thermal, and disclaimer contracts."""
    _require_nvml(isinstance(report, Mapping), "ERR_NVML_SCHEMA", "Report must be a mapping")
    _require_nvml(report.get("nvml_ok") is True, "ERR_NVML_NOT_OK", "nvml_ok must be strictly True")
    _require_nvml(report.get("nvml_available") is True, "ERR_NVML_UNAVAILABLE", "nvml_available must be strictly True")
    _require_nvml(
        report.get("energy_power_status") == ENERGY_CONTROL_TAG,
        "ERR_NVML_STATUS_TAG",
        f"energy_power_status must equal {ENERGY_CONTROL_TAG!r}",
    )
    _require_nvml(
        report.get("energy_disclaimer") == ENERGY_DISCLAIMER,
        "ERR_NVML_DISCLAIMER",
        "Missing or altered mandatory uncontrolled-laptop energy disclaimer",
    )

    samples_n = _require_nonbool_int(report.get("nvml_samples"), "nvml_samples", minimum=2)
    _ = samples_n
    total_tokens = _require_nonbool_int(report.get("total_tokens"), "total_tokens", minimum=1)
    wall_s = _require_finite_float(report.get("wall_s"), "wall_s", allow_zero=False)
    total_j = _require_finite_float(report.get("total_j"), "total_j", allow_zero=False)

    parsed_fields: dict[str, float] = {}
    for key in REQUIRED_NVML_ENERGY_FIELDS:
        _require_nvml(key in report, "ERR_NVML_MISSING_FIELD", f"Missing required NVML field {key!r}")
        allow_zero_temp = (key == "peak_temp_c") and (not require_positive_temp)
        parsed_fields[key] = _require_finite_float(report[key], key, allow_zero=allow_zero_temp)

    avg_w = parsed_fields["nvml_avg_power_w"]
    j_per_tok = parsed_fields["energy_j_per_tok"]
    tok_per_j = parsed_fields["energy_tok_per_j"]
    wh_run = parsed_fields["energy_wh_run"]

    # Cross-field consistency invariants against rounded fields (tolerant of display rounding).
    _require_nvml(
        abs((avg_w * wall_s) - total_j) <= max(0.01 * total_j, 1e-3),
        "ERR_NVML_POWER_DURATION_DRIFT",
        f"nvml_avg_power_w * wall_s ({avg_w * wall_s:.6f}) inconsistent with total_j ({total_j:.6f})",
    )
    _require_nvml(
        abs((j_per_tok * float(total_tokens)) - total_j) <= max(0.01 * total_j, 1e-3),
        "ERR_NVML_TOKEN_ENERGY_DRIFT",
        "energy_j_per_tok * total_tokens inconsistent with total_j",
    )
    _require_nvml(
        abs((j_per_tok * tok_per_j) - 1.0) <= 0.02,
        "ERR_NVML_RECIPROCAL_DRIFT",
        f"energy_j_per_tok * energy_tok_per_j = {j_per_tok * tok_per_j:.6f} != 1.0",
    )
    expected_wh = total_j / 3600.0
    _require_nvml(
        abs(wh_run - expected_wh) <= max(0.01 * expected_wh, 2e-6),
        "ERR_NVML_WH_CONVERSION_DRIFT",
        f"energy_wh_run ({wh_run:.6f}) inconsistent with total_j / 3600 ({expected_wh:.6f})",
    )

    if verify_sha256 and "summary_sha256" in report:
        expected_sha = canonical_nvml_sha256(report)
        _require_nvml(
            report.get("summary_sha256") == expected_sha,
            "ERR_NVML_SHA_MISMATCH",
            "NVML summary_sha256 mismatch",
        )
    return report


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
    """Summarize energy, P-state, graphics/mem/max-SM clocks, and 64-bit throttle regime."""
    from silisense.clock_regime_telemetry import summarize_nvml_clock_samples as _summarize_clock

    return _summarize_clock(
        samples,
        total_tokens=total_tokens,
        wall_s=wall_s,
        raw_e0_mj=raw_e0_mj,
        raw_e1_mj=raw_e1_mj,
        max_temp_c=max_temp_c,
        require_positive_temp=require_positive_temp,
    )


class NvmlEnergyProfiler:
    """100 Hz NVML trapezoidal energy & thermal sampler with fail-closed invariants."""

    def __init__(
        self,
        gpu_index: int = 0,
        interval_s: float = 0.01,
        *,
        backend: NvmlBackend | None = None,
        clock_fn: Callable[[], float] = time.perf_counter,
        fail_closed: bool = True,
        max_temp_c: float | None = None,
        background_poll: bool = True,
        max_samples: int = _MAX_SAMPLES_DEFAULT,
        extended_telemetry: bool = False,
    ) -> None:
        self.gpu_index = _require_nonbool_int(gpu_index, "gpu_index", minimum=0)
        self.interval_s = _require_finite_float(interval_s, "interval_s", allow_zero=False, max_val=10.0)
        _require_nvml(type(fail_closed) is bool, "ERR_NVML_INVALID_ARG", "fail_closed must be bool")
        _require_nvml(type(background_poll) is bool, "ERR_NVML_INVALID_ARG", "background_poll must be bool")
        _require_nvml(type(extended_telemetry) is bool, "ERR_NVML_INVALID_ARG", "extended_telemetry must be bool")
        self._max_samples = _require_nonbool_int(max_samples, "max_samples", minimum=2)
        self.max_temp_c = (
            _require_finite_float(max_temp_c, "max_temp_c", allow_zero=False)
            if max_temp_c is not None
            else None
        )
        self._backend: NvmlBackend = CtypesNvmlBackend() if backend is None else backend
        self._clock_fn = clock_fn
        self._fail_closed = fail_closed
        self._background_poll = background_poll
        self._extended_telemetry = extended_telemetry

        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._samples: list[NvmlSample] = []
        self._t0 = 0.0
        self._t1 = 0.0
        self._e0_mj: int | None = None
        self._e1_mj: int | None = None
        self.nvml_ok = False
        self.err_code = ""
        self.err_msg = ""

    def __enter__(self) -> "NvmlEnergyProfiler":
        try:
            self._backend.open_device(self.gpu_index)
            self.nvml_ok = True
            self._e0_mj = self._backend.read_total_energy_mj()
            self._t0 = float(self._clock_fn())
            self.sample_once()
            if self._background_poll:
                self._stop.clear()
                self._thread = threading.Thread(target=self._loop, daemon=True)
                self._thread.start()
        except NvmlProfilerError as exc:
            self.nvml_ok = False
            self.err_code = exc.code
            self.err_msg = exc.message
            try:
                self._backend.close_device()
            except Exception:
                pass
            if self._fail_closed:
                raise
        except Exception as exc:
            self.nvml_ok = False
            self.err_code = "ERR_NVML_RUNTIME"
            self.err_msg = str(exc)
            try:
                self._backend.close_device()
            except Exception:
                pass
            if self._fail_closed:
                raise NvmlProfilerError(self.err_code, self.err_msg) from exc
        return self

    def _append_sample(self, sample: NvmlSample) -> NvmlSample:
        with self._lock:
            _require_nvml(
                len(self._samples) < self._max_samples,
                "ERR_NVML_SAMPLE_CAP",
                f"Sample cap exceeded ({self._max_samples})",
            )
            if self._samples:
                _require_nvml(
                    sample.timestamp_s >= self._samples[-1].timestamp_s,
                    "ERR_NVML_NON_MONOTONIC_CLOCK",
                    f"Sample timestamp {sample.timestamp_s} < previous {self._samples[-1].timestamp_s}",
                    exit_code=HardwareExitCode.SIGNAL_GATE_FAIL,
                )
            self._samples.append(sample)
        return sample

    def record_sample(
        self,
        *,
        timestamp_s: float,
        power_w: float,
        temp_c: int,
        sm_clock_mhz: int = 0,
        pstate: int = -1,
        graphics_clock_mhz: int = 0,
        mem_clock_mhz: int = 0,
        max_sm_clock_mhz: int = 0,
        throttle_reasons_mask: int = 0,
        max_graphics_clock_mhz: int = 0,
        telemetry_complete: bool = True,
        missing_fields: tuple[str, ...] = (),
    ) -> NvmlSample:
        """Append a validated manual/synthetic sample (thread-safe)."""
        sample = NvmlSample(
            timestamp_s=timestamp_s,
            power_w=power_w,
            temp_c=temp_c,
            sm_clock_mhz=sm_clock_mhz,
            pstate=pstate,
            graphics_clock_mhz=graphics_clock_mhz,
            mem_clock_mhz=mem_clock_mhz,
            max_sm_clock_mhz=max_sm_clock_mhz,
            throttle_reasons_mask=throttle_reasons_mask,
            max_graphics_clock_mhz=max_graphics_clock_mhz,
            telemetry_complete=telemetry_complete,
            missing_fields=missing_fields,
        )
        return self._append_sample(sample)

    def sample_once(self) -> NvmlSample | None:
        if not self.nvml_ok:
            return None
        try:
            if self._extended_telemetry and hasattr(self._backend, "read_extended_sample"):
                ext = self._backend.read_extended_sample()  # type: ignore[attr-defined]
                _require_nvml(
                    isinstance(ext, NvmlSample),
                    "ERR_NVML_SAMPLE_TYPE",
                    f"read_extended_sample must return NvmlSample, got {type(ext).__name__}",
                )
                ts = float(self._clock_fn())
                return self._append_sample(replace(ext, timestamp_s=ts))
            power_w, temp_c, sm_mhz = self._backend.read_sample()
            ts = float(self._clock_fn())
            return self.record_sample(
                timestamp_s=ts,
                power_w=power_w,
                temp_c=temp_c,
                sm_clock_mhz=sm_mhz,
            )
        except SiliSenseValueError as exc:
            self.err_code = exc.code
            self.err_msg = exc.message
            if self._fail_closed:
                if isinstance(exc, NvmlProfilerError):
                    raise
                raise NvmlProfilerError(exc.code, exc.message, exit_code=exc.exit_code) from exc
            return None

    def _loop(self) -> None:
        while not self._stop.wait(self.interval_s):
            try:
                self.sample_once()
            except Exception as exc:
                self.err_code = getattr(exc, "code", "ERR_NVML_POLL_FAILED")
                self.err_msg = str(exc)
                break

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self.nvml_ok:
            self._stop.set()
            if self._thread is not None:
                self._thread.join(timeout=1.0)
            try:
                self.sample_once()
                self._t1 = float(self._clock_fn())
                if self._e0_mj is not None:
                    self._e1_mj = self._backend.read_total_energy_mj()
            except NvmlProfilerError as sample_exc:
                self.err_code = sample_exc.code
                self.err_msg = sample_exc.message
                if exc_type is None and self._fail_closed:
                    self._backend.close_device()
                    raise
            finally:
                self._backend.close_device()

    def summary(
        self,
        total_tokens: int,
        *,
        fail_closed: bool | None = None,
        require_positive_temp: bool = True,
        include_clock_regime: bool | None = None,
    ) -> dict[str, Any]:
        """Finalize energy, thermal, and disclaimer report for `total_tokens`."""
        strict = self._fail_closed if fail_closed is None else bool(fail_closed)
        use_clock = self._extended_telemetry if include_clock_regime is None else bool(include_clock_regime)
        if not self.nvml_ok or self.err_code:
            code = self.err_code or "ERR_NVML_UNAVAILABLE"
            msg = self.err_msg or "NVML profiler did not initialize cleanly"
            if strict:
                raise NvmlProfilerError(code, msg)
            tok_n = _require_nonbool_int(total_tokens, "total_tokens", minimum=1)
            wall_s = max(self._t1 - self._t0, 0.0)
            return {
                "schema": NVML_PROFILER_SCHEMA,
                "nvml_ok": False,
                "nvml_available": False,
                "error_code": code,
                "error": msg,
                "wall_s": round(wall_s, 6),
                "total_tokens": tok_n,
                "energy_power_status": ENERGY_CONTROL_TAG,
                "energy_disclaimer": ENERGY_DISCLAIMER,
            }

        with self._lock:
            samples = list(self._samples)
        wall_s = (self._t1 - self._t0) if self._t1 > self._t0 else None
        try:
            summarizer = summarize_nvml_clock_samples if use_clock else summarize_nvml_samples
            report = summarizer(
                samples,
                total_tokens=total_tokens,
                wall_s=wall_s,
                raw_e0_mj=self._e0_mj,
                raw_e1_mj=self._e1_mj,
                max_temp_c=self.max_temp_c,
                require_positive_temp=require_positive_temp,
            )
            validate_nvml_energy_report(report, require_positive_temp=require_positive_temp)
            return report
        except SiliSenseValueError as exc:
            if strict:
                if isinstance(exc, NvmlProfilerError):
                    raise
                raise NvmlProfilerError(exc.code, exc.message, exit_code=exc.exit_code) from exc
            return {
                "schema": NVML_PROFILER_SCHEMA,
                "nvml_ok": False,
                "nvml_available": False,
                "error_code": exc.code,
                "error": exc.message,
                "wall_s": round(max(self._t1 - self._t0, 0.0), 6),
                "total_tokens": total_tokens,
                "energy_power_status": ENERGY_CONTROL_TAG,
                "energy_disclaimer": ENERGY_DISCLAIMER,
            }


NvmlEnergyMonitor = NvmlEnergyProfiler


def run_nvml_profiler_selftest() -> dict[str, Any]:
    """Deterministic pure-CPU selftest of trapezoidal NVML math and fail-closed guards."""

    class _FakeClock:
        def __init__(self, times: Sequence[float]) -> None:
            self._times = list(times)
            self._idx = 0

        def __call__(self) -> float:
            val = self._times[min(self._idx, len(self._times) - 1)]
            self._idx += 1
            return val

    class _FakeBackend:
        def __init__(self, rows: Sequence[tuple[float, int, int]]) -> None:
            self._rows = list(rows)
            self._idx = 0
            self._closed = False

        def open_device(self, gpu_index: int) -> None:
            _ = gpu_index

        def read_sample(self) -> tuple[float, int, int]:
            row = self._rows[min(self._idx, len(self._rows) - 1)]
            self._idx += 1
            return row

        def read_total_energy_mj(self) -> int | None:
            return 1_000_000 if self._idx == 0 else 1_075_000

        def close_device(self) -> None:
            self._closed = True

    clk = _FakeClock([10.0, 10.0, 10.5, 11.0, 11.0])
    backend = _FakeBackend([(70.0, 68, 1695), (80.0, 74, 1710), (75.0, 72, 1700)])
    with NvmlEnergyProfiler(gpu_index=0, interval_s=0.01, backend=backend, clock_fn=clk, background_poll=False) as prof:
        prof.sample_once()
    rep = prof.summary(total_tokens=100)
    validate_nvml_energy_report(rep)
    for field_name in REQUIRED_NVML_ENERGY_FIELDS:
        _require_nvml(field_name in rep, "SELFTEST_FAIL", f"Missing {field_name}")

    # Negative controls: bool rejection, zero tokens, zero energy, missing disclaimer
    neg_codes: list[str] = []
    for fn in (
        lambda: summarize_nvml_samples([NvmlSample(0.0, 70.0, 60), NvmlSample(1.0, 70.0, 61)], total_tokens=True),  # type: ignore[arg-type]
        lambda: summarize_nvml_samples([NvmlSample(0.0, 70.0, 60)], total_tokens=10),
        lambda: summarize_nvml_samples([NvmlSample(0.0, 0.0, 60), NvmlSample(1.0, 0.0, 61)], total_tokens=10),
        lambda: validate_nvml_energy_report({**rep, "energy_power_status": "CLAIMED_CONTROLLED"}),
    ):
        try:
            fn()
            raise NvmlProfilerError("SELFTEST_FAIL", "Negative control succeeded unexpectedly")
        except NvmlProfilerError as exc:
            neg_codes.append(exc.code)

    out = {
        "schema": NVML_SELFTEST_SCHEMA,
        "passed": True,
        "required_fields": list(REQUIRED_NVML_ENERGY_FIELDS),
        "sample_summary_sha256": rep["summary_sha256"],
        "negative_controls": neg_codes,
    }
    return out


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="SiliSense NVML 4-field energy & thermal profiler.")
    parser.add_argument("--self-test", action="store_true", help="Run deterministic CPU selftest.")
    parser.add_argument("--validate-json", type=Path, help="Validate an existing NVML JSON report.")
    parser.add_argument("--json", action="store_true", help="Emit canonical JSON.")
    args = parser.parse_args(list(argv) if argv is not None else None)

    try:
        if args.validate_json is not None:
            raw = json.loads(args.validate_json.read_text(encoding="utf-8"))
            validate_nvml_energy_report(raw)
            sys.stdout.write(json.dumps({"passed": True, "summary_sha256": raw.get("summary_sha256")}, sort_keys=True) + "\n")
            return 0
        rep = run_nvml_profiler_selftest()
        sys.stdout.write(json.dumps(rep, sort_keys=True) + "\n")
        return 0
    except (NvmlProfilerError, OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        code = exc.code if isinstance(exc, NvmlProfilerError) else "ERR_NVML_IO"
        sys.stderr.write(json.dumps({"passed": False, "error": code, "message": str(exc)}, sort_keys=True) + "\n")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
