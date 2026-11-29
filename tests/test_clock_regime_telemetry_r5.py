"""R5 unit & adversarial negative-control tests for read-only clock regime telemetry (CPU-only)."""

from __future__ import annotations

import contextlib
import ctypes
from fractions import Fraction
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import unittest
from unittest import mock
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from silisense import clock_regime_telemetry as crt
from silisense.errors import SiliSenseValueError
from silisense.nvml_profiler import validate_nvml_energy_report


class _StubClockNs:
    def __init__(self, values: list[int]) -> None:
        self._values = values
        self._idx = 0

    def __call__(self) -> int:
        val = self._values[min(self._idx, len(self._values) - 1)]
        self._idx += 1
        return val


class _StubNvmlBackend:
    def __init__(
        self,
        identities: list[crt.GpuIdentity],
        samples: list[crt.NvmlSample],
        *,
        energy_mj: tuple[int | None, int | None] = (100_000, 125_000),
    ) -> None:
        self._identities = identities
        self._samples = samples
        self._energy_mj = energy_mj
        self._id_idx = 0
        self._s_idx = 0
        self.closed = False
        self.opened_indices: list[int] = []

    def open_device(self, gpu_index: int) -> None:
        self.opened_indices.append(gpu_index)

    def read_sample(self) -> tuple[float, int, int]:
        s = self.read_extended_sample()
        return s.power_w, s.temp_c, s.sm_clock_mhz

    def read_identity(self) -> crt.GpuIdentity:
        val = self._identities[min(self._id_idx, len(self._identities) - 1)]
        self._id_idx += 1
        return val

    def read_extended_sample(self) -> crt.NvmlSample:
        val = self._samples[min(self._s_idx, len(self._samples) - 1)]
        self._s_idx += 1
        return val

    def read_total_energy_mj(self) -> int | None:
        return self._energy_mj[0] if self._s_idx == 0 else self._energy_mj[1]

    def close_device(self) -> None:
        self.closed = True


class _FakeCFunc:
    def __init__(self, fn: Any) -> None:
        self._fn = fn
        self.argtypes: list[Any] = []
        self.restype: Any = None

    def __call__(self, *args: Any) -> Any:
        return self._fn(*args)


class _FakeCtypesLib:
    def __init__(
        self,
        *,
        rc_init: int = 0,
        rc_handle: int = 0,
        rc_pci_handle: int = 0,
        rc_get_index: int = 0,
        get_index_val: int = 2,
        rc_power: int = 0,
        rc_temp: int = 0,
        rc_clock_sm: int = 0,
        rc_clock_gr: int = 0,
        rc_clock_mem: int = 0,
        rc_max_clock: int = 0,
        rc_max_clock_gr: int = 0,
        rc_pstate: int = 0,
        rc_throttle: int = 0,
        rc_uuid: int = 0,
        rc_name: int = 0,
        rc_pci: int = 0,
        rc_energy: int = 0,
        rc_procs_cnt: int = 0,
        rc_procs_list: int = 0,
        clock_sm: int = 1800,
        clock_gr: int = 1800,
        clock_mem: int = 6001,
        max_sm: int = 2100,
        max_gr: int = 2100,
        pstate_val: int = 0,
        throttle_val: int = 0,
        uuid_bytes: bytes = b"GPU-aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee",
        procs_data: list[tuple[int, int]] | None = None,
        procs_override_cnt: int | None = None,
        missing_symbol: str = "",
    ) -> None:
        self._rc_init = rc_init
        self._rc_handle = rc_handle
        self._rc_pci_handle = rc_pci_handle
        self._rc_get_index = rc_get_index
        self._get_index_val = get_index_val
        self._rc_power = rc_power
        self._rc_temp = rc_temp
        self._rc_clock_sm = rc_clock_sm
        self._rc_clock_gr = rc_clock_gr
        self._rc_clock_mem = rc_clock_mem
        self._rc_max_clock = rc_max_clock
        self._rc_max_clock_gr = rc_max_clock_gr
        self._rc_pstate = rc_pstate
        self._rc_throttle = rc_throttle
        self._rc_uuid = rc_uuid
        self._rc_name = rc_name
        self._rc_pci = rc_pci
        self._rc_energy = rc_energy
        self._rc_procs_cnt = rc_procs_cnt
        self._rc_procs_list = rc_procs_list
        self._clock_sm = clock_sm
        self._clock_gr = clock_gr
        self._clock_mem = clock_mem
        self._max_sm = max_sm
        self._max_gr = max_gr
        self._pstate_val = pstate_val
        self._throttle_val = throttle_val
        self._uuid_bytes = uuid_bytes
        self._procs_data = [] if procs_data is None else list(procs_data)
        self._procs_override_cnt = procs_override_cnt
        self._missing = missing_symbol
        self.shutdown_calls = 0

        for attr, fn in (
            ("nvmlInit_v2", self._init),
            ("nvmlShutdown", self._shutdown),
            ("nvmlDeviceGetHandleByIndex_v2", self._handle),
            ("nvmlDeviceGetHandleByPciBusId_v2", self._handle_pci),
            ("nvmlDeviceGetIndex", self._get_index),
            ("nvmlDeviceGetPowerUsage", self._power),
            ("nvmlDeviceGetTemperature", self._temp),
            ("nvmlDeviceGetClockInfo", self._clock),
            ("nvmlDeviceGetTotalEnergyConsumption", self._energy),
            ("nvmlDeviceGetPerformanceState", self._pstate),
            ("nvmlDeviceGetMaxClockInfo", self._max_clock),
            ("nvmlDeviceGetCurrentClocksThrottleReasons", self._throttle),
            ("nvmlDeviceGetUUID", self._uuid),
            ("nvmlDeviceGetName", self._name),
            ("nvmlDeviceGetPciInfo_v3", self._pci),
            ("nvmlDeviceGetComputeRunningProcesses_v2", self._procs),
        ):
            if attr != self._missing:
                setattr(self, attr, _FakeCFunc(fn))

    def _init(self) -> int:
        return self._rc_init

    def _shutdown(self) -> int:
        self.shutdown_calls += 1
        return 0

    def _handle(self, idx: ctypes.c_uint, out: Any) -> int:
        _ = idx
        out._obj.value = 0x1234
        return self._rc_handle

    def _handle_pci(self, bus_id: bytes, out: Any) -> int:
        _ = bus_id
        out._obj.value = 0x5678
        return self._rc_pci_handle

    def _get_index(self, dev: Any, out: Any) -> int:
        _ = dev
        out._obj.value = self._get_index_val
        return self._rc_get_index

    def _power(self, dev: Any, out: Any) -> int:
        _ = dev
        out._obj.value = 45_000
        return self._rc_power

    def _temp(self, dev: Any, sensor: int, out: Any) -> int:
        _ = (dev, sensor)
        out._obj.value = 62
        return self._rc_temp

    def _clock(self, dev: Any, domain: int, out: Any) -> int:
        _ = dev
        if domain == crt.NVML_CLOCK_GRAPHICS:
            out._obj.value = self._clock_gr
            return self._rc_clock_gr
        if domain == crt.NVML_CLOCK_SM:
            out._obj.value = self._clock_sm
            return self._rc_clock_sm
        out._obj.value = self._clock_mem
        return self._rc_clock_mem

    def _max_clock(self, dev: Any, domain: int, out: Any) -> int:
        _ = dev
        if domain == crt.NVML_CLOCK_GRAPHICS:
            out._obj.value = self._max_gr
            return self._rc_max_clock_gr
        out._obj.value = self._max_sm
        return self._rc_max_clock

    def _pstate(self, dev: Any, out: Any) -> int:
        _ = dev
        out._obj.value = self._pstate_val
        return self._rc_pstate

    def _throttle(self, dev: Any, out: Any) -> int:
        _ = dev
        out._obj.value = self._throttle_val
        return self._rc_throttle

    def _energy(self, dev: Any, out: Any) -> int:
        _ = dev
        out._obj.value = 987_654
        return self._rc_energy

    def _uuid(self, dev: Any, buf: Any, length: int) -> int:
        _ = (dev, length)
        buf.value = self._uuid_bytes
        return self._rc_uuid

    def _name(self, dev: Any, buf: Any, length: int) -> int:
        _ = (dev, length)
        buf.value = b"Fake RTX 3080"
        return self._rc_name

    def _pci(self, dev: Any, out: Any) -> int:
        _ = dev
        out._obj.pciDeviceId = 0x249C10DE
        out._obj.busId = b"00000000:01:00.0"
        return self._rc_pci

    def _procs(self, dev: Any, cnt_ref: Any, buf: Any) -> int:
        _ = dev
        if buf is None:
            if self._procs_override_cnt is not None:
                cnt_ref._obj.value = self._procs_override_cnt
                return self._rc_procs_cnt
            cnt_ref._obj.value = len(self._procs_data)
            if self._rc_procs_cnt != 0:
                return self._rc_procs_cnt
            return crt.NVML_ERROR_INSUFFICIENT_SIZE if self._procs_data else 0
        if self._rc_procs_list != 0:
            return self._rc_procs_list
        for idx, (pid, mem_bytes) in enumerate(self._procs_data):
            buf[idx].pid = pid
            buf[idx].usedGpuMemory = mem_bytes
        cnt_ref._obj.value = len(self._procs_data)
        return 0


class TestClockRegimeTelemetryR5(unittest.TestCase):
    def _expect_err(self, code: str, fn: Any) -> crt.ClockRegimeError:
        with self.assertRaises(crt.ClockRegimeError) as ctx:
            fn()
        self.assertEqual(ctx.exception.code, code)
        return ctx.exception

    def _expect_val_err(self, code: str, fn: Any) -> SiliSenseValueError:
        with self.assertRaises(SiliSenseValueError) as ctx:
            fn()
        self.assertEqual(ctx.exception.code, code)
        return ctx.exception

    def test_01_p0_hidden_lgc_clamp_detected(self) -> None:
        self.assertEqual(crt.DEFAULT_SETTLE_S, 0.3)
        self.assertEqual(crt.DEFAULT_MAX_READ_SPAN_NS, 50_000)
        self.assertEqual(crt.DEFAULT_MAX_RETRIES, 5)
        self.assertEqual(crt.DEFAULT_THERMAL_CEILING_C, 85)
        self.assertEqual(crt.DEFAULT_CLAMP_RATIO, Fraction(1, 2))

        samples_flag = [
            crt.NvmlSample(0.0, 38.0, 48, sm_clock_mhz=135, pstate=0, graphics_clock_mhz=135, mem_clock_mhz=877, max_sm_clock_mhz=1380, max_graphics_clock_mhz=1380, throttle_reasons_mask=0x2),
            crt.NvmlSample(0.3, 38.1, 48, sm_clock_mhz=135, pstate=0, graphics_clock_mhz=135, mem_clock_mhz=877, max_sm_clock_mhz=1380, max_graphics_clock_mhz=1380, throttle_reasons_mask=0x2),
        ]
        res_flag = crt.classify_benchmark_clock_regime(samples_flag)
        self.assertEqual(res_flag["benchmark_clock_regime"], "EXTERNAL_CLOCK_CLAMP")
        self.assertEqual(res_flag["benchmark_clock_regime_alias"], "EXTERNALLY_CLOCK_CLAMPED_SUSPECT")
        self.assertFalse(res_flag["is_benchmark_valid"])
        self.assertIn("P0_HIDDEN_LGC_CLAMP", res_flag["flags"])

        # Completely silent -lgc clamp (throttle_mask == 0, P0, 135 MHz vs 1380 MHz max_sm)
        samples_silent = [
            crt.NvmlSample(0.0, 37.8, 46, sm_clock_mhz=135, pstate=0, graphics_clock_mhz=135, mem_clock_mhz=877, max_sm_clock_mhz=1380, max_graphics_clock_mhz=1380, throttle_reasons_mask=0),
            crt.NvmlSample(0.3, 37.9, 46, sm_clock_mhz=135, pstate=0, graphics_clock_mhz=135, mem_clock_mhz=877, max_sm_clock_mhz=1380, max_graphics_clock_mhz=1380, throttle_reasons_mask=0),
        ]
        res_silent = crt.classify_benchmark_clock_regime(samples_silent)
        self.assertEqual(res_silent["benchmark_clock_regime"], "EXTERNAL_CLOCK_CLAMP")
        self.assertEqual(res_silent["min_clock_ratio_q"], "9/92")

        # Boundary test at clamp_ratio == 1/2 (1050/2100 not clamped vs 1049/2100 clamped)
        at_half = [
            crt.NvmlSample(0.0, 60.0, 60, sm_clock_mhz=1050, pstate=0, graphics_clock_mhz=1050, max_sm_clock_mhz=2100, max_graphics_clock_mhz=2100, throttle_reasons_mask=0),
            crt.NvmlSample(0.3, 60.0, 60, sm_clock_mhz=1050, pstate=0, graphics_clock_mhz=1050, max_sm_clock_mhz=2100, max_graphics_clock_mhz=2100, throttle_reasons_mask=0),
        ]
        below_half = [
            crt.NvmlSample(0.0, 60.0, 60, sm_clock_mhz=1049, pstate=0, graphics_clock_mhz=1049, max_sm_clock_mhz=2100, max_graphics_clock_mhz=2100, throttle_reasons_mask=0),
            crt.NvmlSample(0.3, 60.0, 60, sm_clock_mhz=1049, pstate=0, graphics_clock_mhz=1049, max_sm_clock_mhz=2100, max_graphics_clock_mhz=2100, throttle_reasons_mask=0),
        ]
        self.assertEqual(crt.classify_benchmark_clock_regime(at_half)["benchmark_clock_regime"], "NOMINAL_UNCLAMPED")
        self.assertEqual(crt.classify_benchmark_clock_regime(below_half)["benchmark_clock_regime"], "EXTERNAL_CLOCK_CLAMP")

        # probe_gpu_clock_stability must fail closed on EXTERNAL_CLOCK_CLAMP and preserve caller backend
        ident = crt.GpuIdentity(0, "GPU-11111111-2222-3333-4444-555555555555", "Test GPU", "0x249c10de", "00000000:01:00.0")
        backend = _StubNvmlBackend([ident, ident], samples_silent)
        stab = crt.probe_gpu_clock_stability(gpu_index=0, settle_s=0.3, backend=backend, sleep_fn=lambda _s: None)
        self.assertFalse(stab["stable"])
        self.assertEqual(stab["status"], "UNSTABLE_EXTERNAL_CLOCK_CLAMP")
        self.assertFalse(backend.closed)

    def test_02_hw_thermal_slowdown_and_throttle_bitmask_decoding(self) -> None:
        samples = [
            crt.NvmlSample(0.0, 88.0, 82, sm_clock_mhz=1290, pstate=0, graphics_clock_mhz=1290, mem_clock_mhz=6001, max_sm_clock_mhz=2100, max_graphics_clock_mhz=2100, throttle_reasons_mask=crt.THROTTLE_HW_THERMAL_SLOWDOWN | crt.THROTTLE_SW_POWER_CAP),
            crt.NvmlSample(0.3, 86.0, 84, sm_clock_mhz=1245, pstate=0, graphics_clock_mhz=1245, mem_clock_mhz=6001, max_sm_clock_mhz=2100, max_graphics_clock_mhz=2100, throttle_reasons_mask=crt.THROTTLE_HW_THERMAL_SLOWDOWN),
        ]
        res = crt.classify_benchmark_clock_regime(samples)
        self.assertEqual(res["benchmark_clock_regime"], "THERMAL_THROTTLED")
        self.assertFalse(res["is_benchmark_valid"])
        self.assertIn("HW_THERMAL_SLOWDOWN", res["throttle_reasons_decoded"])
        self.assertIn("SW_POWER_CAP", res["throttle_reasons_decoded"])

        # Temperature ceiling boundary: 85 == ceiling triggers thermal; 84 < ceiling does not
        at_ceil = [
            crt.NvmlSample(0.0, 75.0, 85, sm_clock_mhz=1800, pstate=0, graphics_clock_mhz=1800, max_sm_clock_mhz=2100, max_graphics_clock_mhz=2100),
            crt.NvmlSample(0.3, 75.0, 85, sm_clock_mhz=1800, pstate=0, graphics_clock_mhz=1800, max_sm_clock_mhz=2100, max_graphics_clock_mhz=2100),
        ]
        below_ceil = [
            crt.NvmlSample(0.0, 75.0, 84, sm_clock_mhz=1800, pstate=0, graphics_clock_mhz=1800, max_sm_clock_mhz=2100, max_graphics_clock_mhz=2100),
            crt.NvmlSample(0.3, 75.0, 84, sm_clock_mhz=1800, pstate=0, graphics_clock_mhz=1800, max_sm_clock_mhz=2100, max_graphics_clock_mhz=2100),
        ]
        self.assertEqual(crt.classify_benchmark_clock_regime(at_ceil)["benchmark_clock_regime"], "THERMAL_THROTTLED")
        self.assertEqual(crt.classify_benchmark_clock_regime(below_ceil)["benchmark_clock_regime"], "NOMINAL_UNCLAMPED")

        # Unknown & standard 64-bit throttle bits decoded losslessly
        high_names = crt.decode_throttle_reasons((1 << 63) | crt.THROTTLE_SYNC_BOOST | crt.THROTTLE_BOARD_LIMIT | crt.THROTTLE_RELIABILITY)
        self.assertIn("SYNC_BOOST", high_names)
        self.assertIn("BOARD_LIMIT", high_names)
        self.assertIn("RELIABILITY", high_names)
        self.assertIn("UNKNOWN_BIT_63_0x8000000000000000", high_names)

    def test_03_hilo_jitter_meter_rejects_gt_50us_and_wraps(self) -> None:
        meter = crt.HiLoHiJitterMeter(max_read_span_ns=50_000, max_retries=3)
        ok_zero, span_zero = meter.evaluate_span(100, 100)
        self.assertTrue(ok_zero)
        self.assertEqual(span_zero, 0)

        ok_exact, span_exact = meter.evaluate_span(1_000, 51_000)
        self.assertTrue(ok_exact)
        self.assertEqual(span_exact, 50_000)

        ok_spike, span_spike = meter.evaluate_span(100_000, 150_001)
        self.assertFalse(ok_spike)
        self.assertEqual(span_spike, 50_001)

        acc, sp, pl = meter.accept_sample(0, 80_000, {"val": 123})
        self.assertFalse(acc)
        self.assertEqual(sp, 80_000)
        self.assertIsNone(pl)

        clk_retry = _StubClockNs([0, 70_000, 100_000, 160_000, 200_000, 212_000])
        retry_meter = crt.HiLoHiJitterMeter(max_read_span_ns=50_000, max_retries=3, clock_ns_fn=clk_retry)
        val, span_ok = retry_meter.read_bracketed(lambda: 42)
        self.assertEqual(val, 42)
        self.assertEqual(span_ok, 12_000)
        self.assertEqual(retry_meter.stats()["acceptance_ratio_q"], "1/3")

        clk_fail = _StubClockNs([0, 90_000, 100_000, 190_000])
        fail_meter = crt.HiLoHiJitterMeter(max_read_span_ns=50_000, max_retries=2, clock_ns_fn=clk_fail)
        self._expect_err("ERR_JITTER_BUDGET_EXCEEDED", lambda: fail_meter.read_bracketed(lambda: 1))
        self._expect_err("ERR_NON_MONOTONIC_CLOCK", lambda: meter.evaluate_span(500, 499))

        hi_seq = iter([1, 2, 2, 2])
        lo_seq = iter([0xFFFF_FFFE, 7])
        clk_36 = _StubClockNs([0, 10_000, 20_000, 30_000])
        m36 = crt.HiLoHiJitterMeter(max_read_span_ns=50_000, max_retries=3, clock_ns_fn=clk_36)
        v36, s36 = m36.read_split_counter_36bit(lambda: next(hi_seq), lambda: next(lo_seq))
        self.assertEqual(v36, (2 << 32) | 7)
        self.assertEqual(s36, 10_000)
        self.assertEqual(m36.rollover_rejections, 1)
        self.assertEqual(crt.HiLoHiJitterMeter.wrap_delta_36bit(crt.COUNTER_36BIT_MASK - 9, 5), 15)

        hi_roll = iter([0, 1, 1, 2])
        m36_fail = crt.HiLoHiJitterMeter(max_read_span_ns=50_000, max_retries=2, clock_ns_fn=_StubClockNs([0, 1000, 2000, 3000]))
        self._expect_err("ERR_COUNTER_ROLLOVER_UNSTABLE", lambda: m36_fail.read_split_counter_36bit(lambda: next(hi_roll), lambda: 0))

        m36_jit = crt.HiLoHiJitterMeter(max_read_span_ns=50_000, max_retries=1, clock_ns_fn=_StubClockNs([0, 80_000]))
        self._expect_err("ERR_JITTER_BUDGET_EXCEEDED", lambda: m36_jit.read_split_counter_36bit(lambda: 1, lambda: 2))

    def test_04_xid79_fallback_and_identity_guards(self) -> None:
        id_target = crt.GpuIdentity(0, "GPU-11111111-2222-3333-4444-555555555555", "RTX 3080", "0x249c10de", "00000000:01:00.0")
        id_lost = crt.GpuIdentity(1, "LOST", "LOST", "LOST", "LOST", status="GPU_IS_LOST")

        def _xid79(_idx: int, _uuid: str | None) -> crt.GpuIdentity:
            raise crt.ClockRegimeError("ERR_NVIDIA_SMI_FAILED", "rc=2 [GPU is lost]")

        ok_res = crt.resolve_gpu_target_with_xid79_fallback(
            target_index=0,
            target_uuid=id_target.uuid,
            expected_name="RTX 3080",
            expected_pci_device_id="0x249c10de",
            direct_probe_fn=_xid79,
            enumerate_all_fn=lambda: [id_target, id_lost],
        )
        self.assertEqual(ok_res["resolved_mode"], "XID79_PCI_BUS_ID_FALLBACK")
        self.assertEqual(ok_res["resolved_target"], "00000000:01:00.0")
        self.assertTrue(ok_res["read_only_only"])
        self.assertEqual(len(ok_res["fallen_siblings"]), 1)

        self._expect_err(
            "ERR_XID79_TARGET_LOST",
            lambda: crt.resolve_gpu_target_with_xid79_fallback(
                target_index=0,
                target_uuid=id_target.uuid,
                direct_probe_fn=_xid79,
                enumerate_all_fn=lambda: [id_lost],
            ),
        )

        id_dup = crt.GpuIdentity(2, id_target.uuid, "RTX 3080", "0x249c10de", "00000000:02:00.0")
        self._expect_err(
            "ERR_XID79_AMBIGUOUS_MATCH",
            lambda: crt.resolve_gpu_target_with_xid79_fallback(
                target_index=0,
                target_uuid=id_target.uuid,
                direct_probe_fn=_xid79,
                enumerate_all_fn=lambda: [id_target, id_dup],
            ),
        )

        wrong_uuid = crt.GpuIdentity(0, "GPU-99999999-2222-3333-4444-555555555555", "RTX 3080", "0x249c10de", "00000000:01:00.0")
        self._expect_err(
            "ERR_UUID_MISMATCH",
            lambda: crt.resolve_gpu_target_with_xid79_fallback(
                target_index=0,
                target_uuid=id_target.uuid,
                direct_probe_fn=lambda _i, _u: wrong_uuid,
            ),
        )
        self._expect_err(
            "ERR_GPU_MODEL_MISMATCH",
            lambda: crt.resolve_gpu_target_with_xid79_fallback(
                target_index=0,
                expected_name="Other GPU",
                direct_probe_fn=lambda _i, _u: id_target,
            ),
        )
        self._expect_err(
            "ERR_GPU_DEVICE_ID_MISMATCH",
            lambda: crt.resolve_gpu_target_with_xid79_fallback(
                target_index=0,
                expected_pci_device_id="0x123410de",
                direct_probe_fn=lambda _i, _u: id_target,
            ),
        )

        clean_samples = [
            crt.NvmlSample(0.0, 75.0, 66, sm_clock_mhz=1800, pstate=0, graphics_clock_mhz=1800, max_sm_clock_mhz=2100, max_graphics_clock_mhz=2100),
            crt.NvmlSample(0.3, 76.0, 67, sm_clock_mhz=1815, pstate=0, graphics_clock_mhz=1815, max_sm_clock_mhz=2100, max_graphics_clock_mhz=2100),
        ]
        swap_backend = _StubNvmlBackend([id_target, wrong_uuid], clean_samples)
        self._expect_err("ERR_UUID_MISMATCH", lambda: crt.probe_gpu_clock_stability(backend=swap_backend, sleep_fn=lambda _s: None))
        self.assertFalse(swap_backend.closed)

        pci_swap = crt.GpuIdentity(0, id_target.uuid, "RTX 3080", "0x249c10de", "00000000:09:00.0")
        pci_backend = _StubNvmlBackend([id_target, pci_swap], clean_samples)
        self._expect_err("ERR_PCI_BUS_MISMATCH", lambda: crt.probe_gpu_clock_stability(backend=pci_backend, sleep_fn=lambda _s: None))
        self._expect_err(
            "ERR_PCI_BUS_MISMATCH",
            lambda: crt.probe_gpu_clock_stability(
                expected_pci_bus_id="00000000:09:00.0",
                backend=_StubNvmlBackend([id_target, id_target], clean_samples),
                sleep_fn=lambda _s: None,
            ),
        )

    def test_05_clean_nominal_and_other_regimes(self) -> None:
        clean = [
            crt.NvmlSample(0.0, 80.0, 65, sm_clock_mhz=1800, pstate=0, graphics_clock_mhz=1800, mem_clock_mhz=6001, max_sm_clock_mhz=2100, max_graphics_clock_mhz=2100, throttle_reasons_mask=0),
            crt.NvmlSample(1.0, 82.0, 68, sm_clock_mhz=1815, pstate=0, graphics_clock_mhz=1815, mem_clock_mhz=6001, max_sm_clock_mhz=2100, max_graphics_clock_mhz=2100, throttle_reasons_mask=0),
        ]
        summary = crt.summarize_nvml_clock_samples(clean, total_tokens=162, raw_e0_mj=100_000, raw_e1_mj=181_000)
        validate_nvml_energy_report(summary)
        self.assertEqual(summary["benchmark_clock_regime"], "NOMINAL_UNCLAMPED")
        self.assertEqual(summary["benchmark_clock_regime_alias"], "UNTHROTTLED_BOOST")
        self.assertEqual(summary["pstate_min"], 0)
        self.assertEqual(summary["pstate_transitions"], 0)
        self.assertEqual(summary["energy_power_status"], crt.ENERGY_CONTROL_TAG)
        self.assertEqual(summary["summary_sha256"], crt.canonical_sha256(summary))

        slept: list[float] = []
        ident = crt.GpuIdentity(0, "GPU-11111111-2222-3333-4444-555555555555", "RTX 3080", "0x249c10de", "00000000:01:00.0")
        stab = crt.probe_gpu_clock_stability(
            settle_s=0.3,
            backend=_StubNvmlBackend([ident, ident], clean),
            sleep_fn=lambda s: slept.append(s),
        )
        self.assertTrue(stab["stable"])
        self.assertEqual(stab["status"], "STABLE_ACTIVE")
        self.assertEqual(slept, [0.3])

        idle = [
            crt.NvmlSample(0.0, 13.5, 55, sm_clock_mhz=210, pstate=8, graphics_clock_mhz=210, mem_clock_mhz=405, max_sm_clock_mhz=2100, max_graphics_clock_mhz=2100, throttle_reasons_mask=crt.THROTTLE_GPU_IDLE),
            crt.NvmlSample(0.3, 13.5, 55, sm_clock_mhz=210, pstate=8, graphics_clock_mhz=210, mem_clock_mhz=405, max_sm_clock_mhz=2100, max_graphics_clock_mhz=2100, throttle_reasons_mask=crt.THROTTLE_GPU_IDLE),
        ]
        self.assertEqual(crt.classify_benchmark_clock_regime(idle)["benchmark_clock_regime"], "IDLE_STATE")
        idle_res = crt.probe_gpu_clock_stability(allow_idle=False, backend=_StubNvmlBackend([ident, ident], idle), sleep_fn=lambda _s: None)
        self.assertFalse(idle_res["stable"])
        self.assertEqual(idle_res["status"], "UNSTABLE_IDLE_STATE")
        self.assertIn("GPU_IDLE_NOT_ACTIVE", idle_res["reasons"])
        idle_ok = crt.probe_gpu_clock_stability(allow_idle=True, backend=_StubNvmlBackend([ident, ident], idle), sleep_fn=lambda _s: None)
        self.assertTrue(idle_ok["stable"])
        self.assertEqual(idle_ok["status"], "STABLE_IDLE")

        pcap = [
            crt.NvmlSample(0.0, 90.0, 72, sm_clock_mhz=1450, pstate=0, graphics_clock_mhz=1450, max_sm_clock_mhz=2100, max_graphics_clock_mhz=2100, throttle_reasons_mask=crt.THROTTLE_SW_POWER_CAP),
            crt.NvmlSample(0.3, 90.0, 73, sm_clock_mhz=1440, pstate=0, graphics_clock_mhz=1440, max_sm_clock_mhz=2100, max_graphics_clock_mhz=2100, throttle_reasons_mask=crt.THROTTLE_SW_POWER_CAP),
        ]
        self.assertEqual(crt.classify_benchmark_clock_regime(pcap)["benchmark_clock_regime"], "POWER_CAPPED")
        self.assertFalse(crt.probe_gpu_clock_stability(require_unthrottled=True, backend=_StubNvmlBackend([ident, ident], pcap), sleep_fn=lambda _s: None)["stable"])
        pcap_ok = crt.probe_gpu_clock_stability(require_unthrottled=False, backend=_StubNvmlBackend([ident, ident], pcap), sleep_fn=lambda _s: None)
        self.assertTrue(pcap_ok["stable"])
        self.assertEqual(pcap_ok["status"], "STABLE_POWER_CAPPED")

        collapse = [
            crt.NvmlSample(0.0, 75.0, 70, sm_clock_mhz=1800, pstate=0, graphics_clock_mhz=1800, max_sm_clock_mhz=2100, max_graphics_clock_mhz=2100, throttle_reasons_mask=0),
            crt.NvmlSample(0.3, 60.0, 74, sm_clock_mhz=1350, pstate=0, graphics_clock_mhz=1350, max_sm_clock_mhz=2100, max_graphics_clock_mhz=2100, throttle_reasons_mask=0),
        ]
        self.assertEqual(crt.classify_benchmark_clock_regime(collapse)["benchmark_clock_regime"], "DYNAMIC_BOOST_COLLAPSE")
        self.assertFalse(crt.probe_gpu_clock_stability(backend=_StubNvmlBackend([ident, ident], collapse), sleep_fn=lambda _s: None)["stable"])

        pstate_cap = [
            crt.NvmlSample(0.0, 50.0, 62, sm_clock_mhz=1500, pstate=5, graphics_clock_mhz=1500, max_sm_clock_mhz=2100, max_graphics_clock_mhz=2100, throttle_reasons_mask=0),
        ]
        self.assertEqual(crt.classify_benchmark_clock_regime(pstate_cap)["benchmark_clock_regime"], "PSTATE_CAPPED")

        drifted = [
            crt.NvmlSample(0.0, 80.0, 66, sm_clock_mhz=1900, pstate=0, graphics_clock_mhz=1900, max_sm_clock_mhz=2100, max_graphics_clock_mhz=2100),
            crt.NvmlSample(0.3, 72.0, 66, sm_clock_mhz=1550, pstate=0, graphics_clock_mhz=1550, max_sm_clock_mhz=2100, max_graphics_clock_mhz=2100),
        ]
        self.assertFalse(crt.probe_gpu_clock_stability(max_clock_drift_mhz=300, backend=_StubNvmlBackend([ident, ident], drifted), sleep_fn=lambda _s: None)["stable"])
        self.assertTrue(crt.probe_gpu_clock_stability(max_clock_drift_mhz=350, backend=_StubNvmlBackend([ident, ident], drifted), sleep_fn=lambda _s: None)["stable"])

        p_trans = [
            crt.NvmlSample(0.0, 80.0, 66, sm_clock_mhz=1900, pstate=0, graphics_clock_mhz=1900, max_sm_clock_mhz=2100, max_graphics_clock_mhz=2100),
            crt.NvmlSample(0.3, 80.0, 66, sm_clock_mhz=1900, pstate=2, graphics_clock_mhz=1900, max_sm_clock_mhz=2100, max_graphics_clock_mhz=2100),
        ]
        p_trans_res = crt.probe_gpu_clock_stability(backend=_StubNvmlBackend([ident, ident], p_trans), sleep_fn=lambda _s: None)
        self.assertFalse(p_trans_res["stable"])
        self.assertIn("PSTATE_TRANSITION_DURING_SETTLE", p_trans_res["reasons"])

        self.assertTrue(crt.probe_gpu_clock_stability(settle_s=10.0, backend=_StubNvmlBackend([ident, ident], clean), sleep_fn=lambda _s: None)["stable"])

        eq_ts = crt.classify_benchmark_clock_regime([clean[0], clean[0]])
        self.assertEqual(eq_ts["benchmark_clock_regime"], "NOMINAL_UNCLAMPED")
        eq_e = crt.summarize_nvml_clock_samples(clean, total_tokens=10, raw_e0_mj=100, raw_e1_mj=100)
        self.assertEqual(eq_e["raw_counter_total_j"], 0.0)

    def test_06_no_read_firewall_readonly_argv_decimal_and_validation_guards(self) -> None:
        crt.RegisterWindowFirewall.validate_read_access(0, crt.AccessKind.READ_ONLY)
        crt.RegisterWindowFirewall.validate_read_access(crt.NO_READ_WINDOW_START - 4, crt.AccessKind.READ_WRITE)
        crt.RegisterWindowFirewall.validate_read_access(crt.NO_READ_WINDOW_END, crt.AccessKind.READ_ONLY)
        crt.RegisterWindowFirewall.validate_read_access(crt.BAR0_SIZE_BYTES - 4, crt.AccessKind.READ_ONLY)

        self._expect_err("ERR_REGISTER_NO_READ", lambda: crt.RegisterWindowFirewall.validate_read_access(crt.NO_READ_WINDOW_START))
        self._expect_err("ERR_REGISTER_NO_READ", lambda: crt.RegisterWindowFirewall.validate_read_access(0x0098_BC98))
        self._expect_err("ERR_REGISTER_NO_READ", lambda: crt.RegisterWindowFirewall.validate_read_access(0x100, crt.AccessKind.WRITE_ONLY))
        self._expect_err("ERR_REGISTER_UNALIGNED", lambda: crt.RegisterWindowFirewall.validate_read_access(0x102))
        self._expect_err("ERR_OUT_OF_RANGE", lambda: crt.RegisterWindowFirewall.validate_read_access(crt.BAR0_SIZE_BYTES))

        self.assertEqual(crt.RegisterWindowFirewall.verify_pmc_boot_canary(0x1400_00A1, expected=0x1400_00A1), 0x1400_00A1)
        self._expect_err("ERR_PRI_BUS_FAULT", lambda: crt.RegisterWindowFirewall.verify_pmc_boot_canary(0xFFFF_FFFF))
        self._expect_err("ERR_PRI_BUS_FAULT", lambda: crt.RegisterWindowFirewall.verify_pmc_boot_canary(0xBAD0_0007))
        self._expect_err("ERR_PRI_CANARY_MISMATCH", lambda: crt.RegisterWindowFirewall.verify_pmc_boot_canary(0x1400_00A2, expected=0x1400_00A1))

        self.assertEqual(crt.parse_decimal_uint("10#008"), 8)
        self.assertEqual(crt.parse_decimal_uint("09"), 9)
        self.assertEqual(crt.parse_decimal_uint(0), 0)
        self._expect_err("ERR_INVALID_DECIMAL", lambda: crt.parse_decimal_uint("-1"))
        self._expect_err("ERR_INVALID_DECIMAL", lambda: crt.parse_decimal_uint("0x10"))
        self._expect_err("ERR_INVALID_DECIMAL", lambda: crt.parse_decimal_uint(True))  # type: ignore[arg-type]

        ok_min = crt.validate_readonly_nvidia_smi_argv(["nvidia-smi", "--query-gpu=pstate"])
        self.assertEqual(len(ok_min), 2)
        ok_argv = crt.validate_readonly_nvidia_smi_argv(["nvidia-smi", "-i", "0", "--query-gpu=pstate", "--format=csv,noheader"])
        self.assertEqual(ok_argv[0], "nvidia-smi")
        self._expect_err("ERR_INVALID_ARG", lambda: crt.validate_readonly_nvidia_smi_argv("nvidia-smi --query-gpu=pstate"))  # type: ignore[arg-type]
        self._expect_err("ERR_INVALID_ARG", lambda: crt.validate_readonly_nvidia_smi_argv(["nvidia-smi", ""]))
        self._expect_err("ERR_INVALID_ARG", lambda: crt.validate_readonly_nvidia_smi_argv(["nvidia-smi", "--query-gpu=pstate", "-i"]))
        empty_err = self._expect_err("ERR_MUTATION_FORBIDDEN", lambda: crt.validate_readonly_nvidia_smi_argv(["nvidia-smi"]))
        self.assertIn("empty or underspecified", empty_err.message)
        self._expect_err("ERR_MUTATION_FORBIDDEN", lambda: crt.validate_readonly_nvidia_smi_argv(["sudo", "--query-gpu=pstate"]))
        lgc_err = self._expect_err("ERR_MUTATION_FORBIDDEN", lambda: crt.validate_readonly_nvidia_smi_argv(["nvidia-smi", "--query-gpu=pstate", "-lgc", "135,135"]))
        self.assertIn("forbidden GPU clock/state mutation flag", lgc_err.message)
        for bad_argv in (
            ["nvidia-smi", "--lock-gpu-clocks=135,135"],
            ["nvidia-smi", "-rgc"],
            ["nvidia-smi", "--format=csv"],
            ["nvidia-smi", "--query-gpu=pstate", "--unknown-flag"],
        ):
            self._expect_err("ERR_MUTATION_FORBIDDEN", lambda a=bad_argv: crt.validate_readonly_nvidia_smi_argv(a))

        self._expect_err("ERR_INVALID_ARG", lambda: crt.canonical_sha256(["not", "mapping"]))  # type: ignore[arg-type]
        self._expect_err("ERR_INVALID_DECIMAL", lambda: crt.parse_decimal_uint(-1))
        self._expect_err("ERR_INVALID_ARG", lambda: crt.RegisterWindowFirewall.validate_read_access(0, "READ_ONLY"))  # type: ignore[arg-type]
        self._expect_err("ERR_GPU_IDENTITY", lambda: crt.GpuIdentity(0, "", "X", "0x1", "0000:01:00.0", status="GPU_IS_LOST"))
        self._expect_err("ERR_GPU_IDENTITY", lambda: crt.GpuIdentity(0, "GPU-1", "", "0x1", "0000:01:00.0", status="GPU_IS_LOST"))
        self._expect_err("ERR_GPU_IDENTITY", lambda: crt.GpuIdentity(0, "GPU-1", "X", "", "0000:01:00.0", status="GPU_IS_LOST"))
        self._expect_err("ERR_GPU_IDENTITY", lambda: crt.GpuIdentity(0, "GPU-1", "X", "0x1", "", status="GPU_IS_LOST"))
        self._expect_err("ERR_GPU_IDENTITY", lambda: crt.GpuIdentity(0, "GPU-1", "X", "0x1", "0000:01:00.0", status="BAD"))
        self._expect_err("ERR_GPU_IDENTITY", lambda: crt.GpuIdentity(0, "NOT-UUID", "X", "0x1", "0000:01:00.0"))
        self._expect_err("ERR_GPU_IDENTITY", lambda: crt.GpuIdentity(0, "GPU-1", "X", "0x1", "BAD-PCI"))
        self._expect_err("ERR_GPU_IDENTITY", lambda: crt.resolve_gpu_target_with_xid79_fallback(target_uuid="BAD-UUID"))

        def _xid79_sub(_i: int, _u: str | None) -> crt.GpuIdentity:
            raise crt.ClockRegimeError("ERR_NVIDIA_SMI_FAILED", "rc=2 [GPU is lost]")

        ok_enum_proc = subprocess.CompletedProcess(
            ["nvidia-smi"], 0,
            stdout="0, GPU-11111111-2222-3333-4444-555555555555, RTX 3080, 0x249c10de, 00000000:01:00.0\n1, [GPU is lost], [GPU is lost], [GPU is lost], [GPU is lost]\n",
            stderr="",
        )
        with mock.patch.object(subprocess, "run", return_value=ok_enum_proc):
            r_sub = crt.resolve_gpu_target_with_xid79_fallback(
                target_index=0,
                target_uuid="GPU-11111111-2222-3333-4444-555555555555",
                direct_probe_fn=_xid79_sub,
            )
            self.assertEqual(r_sub["resolved_mode"], "XID79_PCI_BUS_ID_FALLBACK")

        bad_enum_rc = subprocess.CompletedProcess(["nvidia-smi"], 1, stdout="", stderr="failed")
        with mock.patch.object(subprocess, "run", return_value=bad_enum_rc):
            self._expect_err(
                "ERR_NVIDIA_SMI_FAILED",
                lambda: crt.resolve_gpu_target_with_xid79_fallback(
                    target_uuid="GPU-11111111-2222-3333-4444-555555555555",
                    direct_probe_fn=_xid79_sub,
                ),
            )

        bad_enum_cols = subprocess.CompletedProcess(["nvidia-smi"], 0, stdout="0, GPU-1, RTX\n", stderr="")
        with mock.patch.object(subprocess, "run", return_value=bad_enum_cols):
            self._expect_err(
                "ERR_NVIDIA_SMI_PARSE",
                lambda: crt.resolve_gpu_target_with_xid79_fallback(
                    target_uuid="GPU-11111111-2222-3333-4444-555555555555",
                    direct_probe_fn=_xid79_sub,
                ),
            )

        self._expect_err("ERR_INVALID_ARG", lambda: crt.classify_benchmark_clock_regime("bad"))  # type: ignore[arg-type]
        self._expect_err("ERR_SAMPLE_TYPE", lambda: crt.classify_benchmark_clock_regime([object()]))  # type: ignore[list-item]
        self._expect_err("ERR_NVML_INSUFFICIENT_SAMPLES", lambda: crt.summarize_nvml_clock_samples([crt.NvmlSample(0.0, 50.0, 60)], total_tokens=10))
        self._expect_err("ERR_NVML_ZERO_DURATION", lambda: crt.summarize_nvml_clock_samples([crt.NvmlSample(0.0, 50.0, 60), crt.NvmlSample(0.0, 50.0, 61)], total_tokens=10))
        self._expect_val_err("ERR_NVML_INVALID_ARG", lambda: crt.NvmlSample(0.0, 50.0, 60, pstate=True))  # type: ignore[arg-type]
        self._expect_val_err("ERR_NVML_INVALID_ARG", lambda: crt.NvmlSample(True, 50.0, 60))  # type: ignore[arg-type]
        self._expect_val_err("ERR_NVML_NON_FINITE", lambda: crt.NvmlSample(0.0, float("nan"), 60))
        self._expect_val_err("ERR_NVML_NEGATIVE_VALUE", lambda: crt.NvmlSample(0.0, -0.1, 60))
        self._expect_val_err("ERR_NVML_INVALID_ARG", lambda: crt.NvmlSample(0.0, 50.0, 60, pstate=-2))
        self._expect_val_err("ERR_NVML_OUT_OF_RANGE", lambda: crt.NvmlSample(0.0, 50.0, 60, pstate=16))
        self._expect_val_err("ERR_NVML_OUT_OF_RANGE", lambda: crt.NvmlSample(0.0, 50.0, 60, throttle_reasons_mask=crt.UINT64_LIMIT))
        self._expect_err("ERR_NON_POSITIVE", lambda: crt.summarize_nvml_clock_samples([crt.NvmlSample(0.0, 50.0, 60), crt.NvmlSample(1.0, 50.0, 61)], total_tokens=10, wall_s=0.0))
        self._expect_err("ERR_NVML_ZERO_ENERGY", lambda: crt.summarize_nvml_clock_samples([crt.NvmlSample(0.0, 0.0, 60), crt.NvmlSample(1.0, 0.0, 61)], total_tokens=10))
        self._expect_err("ERR_NVML_MISSING_THERMAL", lambda: crt.summarize_nvml_clock_samples([crt.NvmlSample(0.0, 50.0, 0), crt.NvmlSample(1.0, 50.0, 0)], total_tokens=10, require_positive_temp=True))
        self._expect_err("ERR_NVML_THERMAL_LIMIT", lambda: crt.summarize_nvml_clock_samples([crt.NvmlSample(0.0, 50.0, 60), crt.NvmlSample(1.0, 50.0, 91)], total_tokens=10, max_temp_c=90.0))
        self._expect_err("ERR_NVML_COUNTER_REGRESSION", lambda: crt.summarize_nvml_clock_samples([crt.NvmlSample(0.0, 50.0, 60), crt.NvmlSample(1.0, 50.0, 61)], total_tokens=10, raw_e0_mj=200, raw_e1_mj=199))
        self._expect_err("ERR_NON_MONOTONIC_CLOCK", lambda: crt.classify_benchmark_clock_regime([crt.NvmlSample(1.0, 50.0, 60), crt.NvmlSample(0.5, 50.0, 60)]))
        self._expect_err("ERR_EMPTY_SAMPLES", lambda: crt.classify_benchmark_clock_regime([]))
        self._expect_err("ERR_INVALID_ARG", lambda: crt.classify_benchmark_clock_regime([crt.NvmlSample(0.0, 50.0, 60)], clamp_ratio=Fraction(1, 1)))
        self._expect_err("ERR_INVALID_ARG", lambda: crt.classify_benchmark_clock_regime([crt.NvmlSample(0.0, 50.0, 60)], boost_collapse_drop=Fraction(0, 1)))
        self._expect_err("ERR_OUT_OF_RANGE", lambda: crt.probe_gpu_clock_stability(settle_s=11.0, backend=_StubNvmlBackend([crt.GpuIdentity(0, "GPU-1", "X", "0x1", "0000:01:00.0")], [crt.NvmlSample(0.0, 50.0, 60)])))
        self._expect_err("ERR_INVALID_ARG", lambda: crt.probe_gpu_clock_stability(allow_idle=1))  # type: ignore[arg-type]
        self._expect_err("ERR_INVALID_ARG", lambda: crt.probe_gpu_clock_stability(require_unthrottled=1))  # type: ignore[arg-type]
        self._expect_err("ERR_INVALID_ARG", lambda: crt.probe_gpu_clock_stability(gpu_index=True))  # type: ignore[arg-type]
        self._expect_err("ERR_OUT_OF_RANGE", lambda: crt.probe_gpu_clock_stability(gpu_index=-1))
        self._expect_err("ERR_INVALID_ARG", lambda: crt.probe_gpu_clock_stability(settle_s="0.3"))  # type: ignore[arg-type]
        self._expect_err("ERR_NON_FINITE", lambda: crt.probe_gpu_clock_stability(settle_s=float("nan")))
        self._expect_err("ERR_NEGATIVE_VALUE", lambda: crt.probe_gpu_clock_stability(settle_s=-0.1))
        self._expect_err("ERR_INVALID_ARG", lambda: crt.decode_throttle_reasons(True))  # type: ignore[arg-type]
        self._expect_err("ERR_INVALID_ARG", lambda: crt.decode_throttle_reasons(-1))
        self._expect_err("ERR_OUT_OF_RANGE", lambda: crt.decode_throttle_reasons(1 << 64))

    def test_07_ctypes_readonly_backend_error_paths_and_inproc_cli(self) -> None:
        fake_ok = _FakeCtypesLib()
        with mock.patch.object(ctypes, "CDLL", return_value=fake_ok):
            b = crt.CtypesReadOnlyNvmlBackend()
            self._expect_err("ERR_NVML_NOT_OPEN", b.read_identity)
            self._expect_err("ERR_NVML_NOT_OPEN", b.read_extended_sample)
            self.assertIsNone(b.read_total_energy_mj())
            b.open_device(0)
            ident = b.read_identity()
            self.assertEqual(ident.pci_device_id, "0x249c10de")
            smp = b.read_extended_sample(timestamp_s=0.5)
            self.assertEqual(smp.graphics_clock_mhz, 1800)
            self.assertEqual(smp.max_graphics_clock_mhz, 2100)
            self.assertTrue(smp.telemetry_complete)
            self.assertEqual(b.read_total_energy_mj(), 987_654)
            self.assertEqual(b.read_compute_running_processes(), [])
            b.close_device()
            self.assertEqual(fake_ok.shutdown_calls, 1)

        with mock.patch.object(ctypes, "CDLL", side_effect=OSError("missing")):
            self._expect_err("ERR_NVML_LIBRARY_LOAD", lambda: crt.CtypesReadOnlyNvmlBackend().open_device(0))
        with mock.patch.object(ctypes, "CDLL", return_value=_FakeCtypesLib(missing_symbol="nvmlInit_v2")):
            self._expect_err("ERR_NVML_SYMBOL_MISSING", lambda: crt.CtypesReadOnlyNvmlBackend().open_device(0))
        with mock.patch.object(ctypes, "CDLL", return_value=_FakeCtypesLib(rc_init=6)):
            self._expect_err("ERR_NVML_INIT_FAILED", lambda: crt.CtypesReadOnlyNvmlBackend().open_device(0))
        bad_h = _FakeCtypesLib(rc_handle=3)
        with mock.patch.object(ctypes, "CDLL", return_value=bad_h):
            self._expect_err("ERR_NVML_HANDLE_FAILED", lambda: crt.CtypesReadOnlyNvmlBackend().open_device(0))
        self.assertEqual(bad_h.shutdown_calls, 1)

        with mock.patch.object(ctypes, "CDLL", return_value=_FakeCtypesLib(rc_power=9)):
            b_pow = crt.CtypesReadOnlyNvmlBackend()
            b_pow.open_device(0)
            self._expect_err("ERR_NVML_POWER_READ_FAILED", b_pow.read_extended_sample)
            b_pow.close_device()

        with mock.patch.object(ctypes, "CDLL", return_value=_FakeCtypesLib(rc_temp=9)):
            b_tmp = crt.CtypesReadOnlyNvmlBackend()
            b_tmp.open_device(0)
            self._expect_err("ERR_NVML_TEMP_READ_FAILED", b_tmp.read_extended_sample)
            b_tmp.close_device()

        for field_rc in ({"rc_uuid": 4}, {"rc_name": 4}, {"rc_pci": 4}, {"uuid_bytes": b"\xff\xfe"}):
            with mock.patch.object(ctypes, "CDLL", return_value=_FakeCtypesLib(**field_rc)):
                b_id = crt.CtypesReadOnlyNvmlBackend()
                b_id.open_device(0)
                self._expect_err("ERR_NVML_IDENTITY_FAILED", b_id.read_identity)
                b_id.close_device()

        with mock.patch.object(ctypes, "CDLL", return_value=_FakeCtypesLib(rc_energy=5)):
            b_e = crt.CtypesReadOnlyNvmlBackend()
            b_e.open_device(0)
            self.assertIsNone(b_e.read_total_energy_mj())
            b_e.close_device()

        out_buf = io.StringIO()
        with contextlib.redirect_stdout(out_buf):
            self.assertEqual(crt.main(["--self-test", "--json"]), 0)
        parsed = json.loads(out_buf.getvalue())
        self.assertTrue(parsed["passed"])

        ok_apps = subprocess.CompletedProcess(["nvidia-smi"], 0, stdout="", stderr="")
        live_buf = io.StringIO()
        with mock.patch.object(ctypes, "CDLL", return_value=_FakeCtypesLib()), mock.patch.object(subprocess, "run", return_value=ok_apps):
            with contextlib.redirect_stdout(live_buf):
                self.assertEqual(crt.main(["--live-readonly", "--settle-s", "0.0"]), 0)
        live_rep = json.loads(live_buf.getvalue())
        self.assertEqual(live_rep["cuda_contexts_created"], 0)
        self.assertEqual(live_rep["vram_allocated_mib"], 0)

        err_buf = io.StringIO()
        with contextlib.redirect_stderr(err_buf):
            self.assertEqual(crt.main(["--live-readonly", "--settle-s", "99.0"]), 2)
        self.assertIn("ERR_OUT_OF_RANGE", err_buf.getvalue())

    def test_08_incomplete_telemetry_throttle_bits_split_clocks_and_lifecycle(self) -> None:
        getter_cases = (
            ({"rc_clock_sm": 1}, "sm_clock_mhz"),
            ({"clock_sm": 0}, "sm_clock_mhz"),
            ({"rc_clock_gr": 1}, "graphics_clock_mhz"),
            ({"clock_gr": 0}, "graphics_clock_mhz"),
            ({"rc_clock_mem": 1}, "mem_clock_mhz"),
            ({"clock_mem": 0}, "mem_clock_mhz"),
            ({"rc_max_clock": 1}, "max_sm_clock_mhz"),
            ({"max_sm": 0}, "max_sm_clock_mhz"),
            ({"rc_max_clock_gr": 1}, "max_graphics_clock_mhz"),
            ({"max_gr": 0}, "max_graphics_clock_mhz"),
            ({"rc_pstate": 1}, "pstate"),
            ({"pstate_val": -1}, "pstate"),
            ({"rc_throttle": 1}, "throttle_reasons_mask"),
            ({"missing_symbol": "nvmlDeviceGetMaxClockInfo"}, "max_sm_clock_mhz"),
            ({"missing_symbol": "nvmlDeviceGetPerformanceState"}, "pstate"),
            ({"missing_symbol": "nvmlDeviceGetCurrentClocksThrottleReasons"}, "throttle_reasons_mask"),
        )
        for kwargs, expected_field in getter_cases:
            with mock.patch.object(ctypes, "CDLL", return_value=_FakeCtypesLib(**kwargs)):
                b_inc = crt.CtypesReadOnlyNvmlBackend()
                b_inc.open_device(0)
                s0 = b_inc.read_extended_sample(timestamp_s=0.0)
                s1 = b_inc.read_extended_sample(timestamp_s=0.3)
                b_inc.close_device()
            self.assertFalse(s0.telemetry_complete, kwargs)
            self.assertIn(expected_field, s0.missing_fields, kwargs)
            reg = crt.classify_benchmark_clock_regime([s0, s1])
            self.assertEqual(reg["benchmark_clock_regime"], "TELEMETRY_INCOMPLETE", kwargs)
            self.assertEqual(reg["benchmark_clock_regime_alias"], "INDETERMINATE", kwargs)
            self.assertFalse(reg["is_benchmark_valid"], kwargs)
            self.assertIn(expected_field, reg["missing_fields"], kwargs)

        raw_zero = [crt.NvmlSample(0.0, 50.0, 60), crt.NvmlSample(0.3, 50.0, 60)]
        self.assertEqual(crt.classify_benchmark_clock_regime(raw_zero)["benchmark_clock_regime"], "TELEMETRY_INCOMPLETE")
        explicit_inc = [
            crt.NvmlSample(0.0, 50.0, 60, sm_clock_mhz=1800, pstate=0, graphics_clock_mhz=1800, max_sm_clock_mhz=2100, max_graphics_clock_mhz=2100, telemetry_complete=False),
            crt.NvmlSample(0.3, 50.0, 60, sm_clock_mhz=1800, pstate=0, graphics_clock_mhz=1800, max_sm_clock_mhz=2100, max_graphics_clock_mhz=2100, telemetry_complete=False),
        ]
        self.assertEqual(crt.classify_benchmark_clock_regime(explicit_inc)["benchmark_clock_regime"], "TELEMETRY_INCOMPLETE")
        self._expect_val_err("ERR_NVML_INVALID_ARG", lambda: crt.NvmlSample(0.0, 50.0, 60, telemetry_complete=1))  # type: ignore[arg-type]
        self._expect_val_err("ERR_NVML_INVALID_ARG", lambda: crt.NvmlSample(0.0, 50.0, 60, telemetry_complete=False, missing_fields=[""]))  # type: ignore[arg-type]
        self._expect_val_err("ERR_NVML_INVALID_ARG", lambda: crt.NvmlSample(0.0, 50.0, 60, telemetry_complete=True, missing_fields=("pstate",)))

        ident = crt.GpuIdentity(0, "GPU-11111111-2222-3333-4444-555555555555", "RTX 3080", "0x249c10de", "00000000:01:00.0")
        inc_stab = crt.probe_gpu_clock_stability(backend=_StubNvmlBackend([ident, ident], raw_zero), sleep_fn=lambda _s: None)
        self.assertFalse(inc_stab["stable"])
        self.assertEqual(inc_stab["status"], "UNSTABLE_TELEMETRY_INCOMPLETE")

        for bit in (
            crt.THROTTLE_SYNC_BOOST,
            crt.THROTTLE_DISPLAY_CLOCK_SETTING,
            crt.THROTTLE_BOARD_LIMIT,
            crt.THROTTLE_RELIABILITY,
            1 << 63,
            crt.THROTTLE_GPU_IDLE | (1 << 63),
            crt.THROTTLE_APPLICATIONS_CLOCKS_SETTING,
        ):
            s_t = [
                crt.NvmlSample(0.0, 80.0, 65, sm_clock_mhz=2100, pstate=0, graphics_clock_mhz=2100, max_sm_clock_mhz=2100, max_graphics_clock_mhz=2100, throttle_reasons_mask=bit),
                crt.NvmlSample(0.3, 80.0, 65, sm_clock_mhz=2100, pstate=0, graphics_clock_mhz=2100, max_sm_clock_mhz=2100, max_graphics_clock_mhz=2100, throttle_reasons_mask=bit),
            ]
            r_t = crt.classify_benchmark_clock_regime(s_t)
            self.assertEqual(r_t["benchmark_clock_regime"], "THROTTLED_OR_UNKNOWN_REASON", f"0x{bit:x}")
            self.assertFalse(r_t["is_benchmark_valid"], f"0x{bit:x}")
            self.assertEqual(r_t["throttle_active_fraction_q"], "1", f"0x{bit:x}")
            stab_t = crt.probe_gpu_clock_stability(require_unthrottled=False, backend=_StubNvmlBackend([ident, ident], s_t), sleep_fn=lambda _s: None)
            self.assertFalse(stab_t["stable"])

        for seq_clks in ((135, 1900), (1900, 135)):
            s_het = [
                crt.NvmlSample(0.0, 45.0, 50, sm_clock_mhz=seq_clks[0], pstate=0, graphics_clock_mhz=seq_clks[0], max_sm_clock_mhz=2100, max_graphics_clock_mhz=2100, throttle_reasons_mask=0),
                crt.NvmlSample(0.3, 75.0, 60, sm_clock_mhz=seq_clks[1], pstate=0, graphics_clock_mhz=seq_clks[1], max_sm_clock_mhz=2100, max_graphics_clock_mhz=2100, throttle_reasons_mask=0),
            ]
            r_het = crt.classify_benchmark_clock_regime(s_het)
            self.assertEqual(r_het["benchmark_clock_regime"], "EXTERNAL_CLOCK_CLAMP")
            self.assertIn("P0_HIDDEN_LGC_CLAMP", r_het["flags"])
            self.assertFalse(r_het["is_benchmark_valid"])

        sm_clamped = [
            crt.NvmlSample(0.0, 60.0, 55, sm_clock_mhz=135, pstate=0, graphics_clock_mhz=1800, max_sm_clock_mhz=2100, max_graphics_clock_mhz=2100),
            crt.NvmlSample(0.3, 60.0, 55, sm_clock_mhz=135, pstate=0, graphics_clock_mhz=1800, max_sm_clock_mhz=2100, max_graphics_clock_mhz=2100),
        ]
        gr_clamped = [
            crt.NvmlSample(0.0, 60.0, 55, sm_clock_mhz=1800, pstate=0, graphics_clock_mhz=135, max_sm_clock_mhz=2100, max_graphics_clock_mhz=2100),
            crt.NvmlSample(0.3, 60.0, 55, sm_clock_mhz=1800, pstate=0, graphics_clock_mhz=135, max_sm_clock_mhz=2100, max_graphics_clock_mhz=2100),
        ]
        self.assertEqual(crt.classify_benchmark_clock_regime(sm_clamped)["benchmark_clock_regime"], "EXTERNAL_CLOCK_CLAMP")
        self.assertEqual(crt.classify_benchmark_clock_regime(gr_clamped)["benchmark_clock_regime"], "EXTERNAL_CLOCK_CLAMP")

        mid_drop = [
            crt.NvmlSample(0.0, 75.0, 65, sm_clock_mhz=1800, pstate=0, graphics_clock_mhz=1800, max_sm_clock_mhz=2100, max_graphics_clock_mhz=2100),
            crt.NvmlSample(0.15, 65.0, 66, sm_clock_mhz=1200, pstate=0, graphics_clock_mhz=1200, max_sm_clock_mhz=2100, max_graphics_clock_mhz=2100),
            crt.NvmlSample(0.3, 75.0, 65, sm_clock_mhz=1800, pstate=0, graphics_clock_mhz=1800, max_sm_clock_mhz=2100, max_graphics_clock_mhz=2100),
        ]
        self.assertEqual(crt.classify_benchmark_clock_regime(mid_drop)["benchmark_clock_regime"], "DYNAMIC_BOOST_COLLAPSE")

        ok_smi_cases = (
            ["/usr/bin/nvidia-smi", f"--id={'0' * 16}", "--query-gpu=pstate,name", "--format=csv,noheader"],
            ["nvidia-smi", "-i=00000000:01:00.0", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader,nounits"],
            ["nvidia-smi", "--id=GPU-11111111-2222-3333-4444-555555555555", "--query-gpu=pstate"],
        )
        for ok_argv in ok_smi_cases:
            self.assertEqual(crt.validate_readonly_nvidia_smi_argv(ok_argv), ok_argv)

        bad_smi_cases = (
            ["/tmp/evil/nvidia-smi", "--query-gpu=pstate"],
            ["./nvidia-smi", "--query-gpu=pstate"],
            ["nvidia-smi", "-i", "-lgc", "--query-gpu=name"],
            ["nvidia-smi", "-i", "bad-id", "--query-gpu=name"],
            ["nvidia-smi", "-i", "0" * 17, "--query-gpu=name"],
            ["nvidia-smi", "--id=", "--query-gpu=name"],
            ["nvidia-smi", "--id=-lgc", "--query-gpu=name"],
            ["nvidia-smi", "--query-gpu="],
            ["nvidia-smi", "--query-gpu=pstate,"],
            ["nvidia-smi", "--query-gpu= pstate"],
            ["nvidia-smi", "--query-gpu=evil.field"],
            ["nvidia-smi", "--query-compute-apps=evil"],
            ["nvidia-smi", "--query-gpu=pstate", "--format="],
            ["nvidia-smi", "--query-gpu=pstate", "--format=noheader"],
            ["nvidia-smi", "--query-gpu=pstate", "--format=csv,csv"],
        )
        for bad_argv in bad_smi_cases:
            self._expect_err("ERR_MUTATION_FORBIDDEN", lambda a=bad_argv: crt.validate_readonly_nvidia_smi_argv(a))

        # Double open_device(), open_device_by_pci_bus_id lifecycle, & _gpu_index reset
        fake_m3 = _FakeCtypesLib()
        with mock.patch.object(ctypes, "CDLL", return_value=fake_m3):
            b_m3 = crt.CtypesReadOnlyNvmlBackend()
            b_m3.open_device(0)
            b_m3.open_device(1)
            b_m3.open_device_by_pci_bus_id("00000000:01:00.0")
            self.assertEqual(b_m3.read_identity().gpu_index, 2)
            b_m3.close_device()
            self.assertEqual(b_m3._gpu_index, 0)
        self.assertEqual(fake_m3.shutdown_calls, 3)

        # When nvmlDeviceGetIndex fails after prior open_device(3), _gpu_index resets to 0 instead of retaining 3
        with mock.patch.object(ctypes, "CDLL", return_value=_FakeCtypesLib(rc_get_index=9)):
            b_idx_reset = crt.CtypesReadOnlyNvmlBackend()
            b_idx_reset.open_device(3)
            b_idx_reset.open_device_by_pci_bus_id("00000000:01:00.0")
            self.assertEqual(b_idx_reset.read_identity().gpu_index, 0)
            b_idx_reset.close_device()

        self._expect_err("ERR_GPU_IDENTITY", lambda: crt.CtypesReadOnlyNvmlBackend().open_device_by_pci_bus_id("BAD-PCI"))
        with mock.patch.object(ctypes, "CDLL", return_value=_FakeCtypesLib(missing_symbol="nvmlDeviceGetHandleByPciBusId_v2")):
            self._expect_err("ERR_NVML_SYMBOL_MISSING", lambda: crt.CtypesReadOnlyNvmlBackend().open_device_by_pci_bus_id("00000000:01:00.0"))
        bad_pci_h = _FakeCtypesLib(rc_pci_handle=4)
        with mock.patch.object(ctypes, "CDLL", return_value=bad_pci_h):
            self._expect_err("ERR_NVML_HANDLE_FAILED", lambda: crt.CtypesReadOnlyNvmlBackend().open_device_by_pci_bus_id("00000000:01:00.0"))
        self.assertEqual(bad_pci_h.shutdown_calls, 1)

        hex_uuid_low = "GPU-aaaa1111-2222-3333-4444-555555555555"
        upper_ident = crt.GpuIdentity(0, "GPU-AAAA1111-2222-3333-4444-555555555555", "RTX 3080", "0x249c10de", "00000000:01:00.0")
        self.assertEqual(
            crt.resolve_gpu_target_with_xid79_fallback(
                target_index=0,
                target_uuid=hex_uuid_low,
                direct_probe_fn=lambda _i, _u: upper_ident,
            )["resolved_mode"],
            "DIRECT",
        )
        self.assertEqual(
            crt.resolve_gpu_target_with_xid79_fallback(
                target_index=0,
                target_uuid=hex_uuid_low,
                direct_probe_fn=lambda _i, _u: crt.GpuIdentity(0, "LOST", "LOST", "LOST", "LOST", status="GPU_IS_LOST"),
                enumerate_all_fn=lambda: [upper_ident],
            )["resolved_mode"],
            "XID79_PCI_BUS_ID_FALLBACK",
        )
        for non_xid_err in (
            crt.ClockRegimeError("ERR_NVML_INIT_FAILED", "init fail"),
            crt.ClockRegimeError("ERR_NVIDIA_SMI_FAILED", "permission denied"),
        ):
            self._expect_err(
                non_xid_err.code,
                lambda e=non_xid_err: crt.resolve_gpu_target_with_xid79_fallback(
                    target_uuid=ident.uuid,
                    direct_probe_fn=lambda _i, _u, ex=e: (_ for _ in ()).throw(ex),
                    enumerate_all_fn=lambda: [ident],
                ),
            )
        for xid_err in (
            crt.ClockRegimeError("ERR_NVML_HANDLE_FAILED", "handle lost"),
            crt.ClockRegimeError("ERR_NVML_IDENTITY_FAILED", "id lost"),
            crt.ClockRegimeError("ERR_NVIDIA_SMI_FAILED", "Xid 79 fallen off bus"),
        ):
            res_x = crt.resolve_gpu_target_with_xid79_fallback(
                target_uuid=ident.uuid,
                direct_probe_fn=lambda _i, _u, ex=xid_err: (_ for _ in ()).throw(ex),
                enumerate_all_fn=lambda: [ident],
            )
            self.assertEqual(res_x["resolved_mode"], "XID79_PCI_BUS_ID_FALLBACK")
        self._expect_err(
            "ERR_XID79_IDENTITY_REQUIRED",
            lambda: crt.resolve_gpu_target_with_xid79_fallback(
                target_uuid=None,
                direct_probe_fn=lambda _i, _u: (_ for _ in ()).throw(crt.ClockRegimeError("ERR_NVML_HANDLE_FAILED", "lost")),
                enumerate_all_fn=lambda: [ident],
            ),
        )
        self._expect_err("ERR_INVALID_ARG", lambda: crt.resolve_gpu_target_with_xid79_fallback(expected_name=" "))
        self._expect_err("ERR_INVALID_ARG", lambda: crt.resolve_gpu_target_with_xid79_fallback(expected_pci_device_id=" "))

        clean2 = [
            crt.NvmlSample(0.0, 80.0, 66, sm_clock_mhz=1800, pstate=0, graphics_clock_mhz=1800, max_sm_clock_mhz=2100, max_graphics_clock_mhz=2100),
            crt.NvmlSample(0.3, 81.0, 67, sm_clock_mhz=1815, pstate=0, graphics_clock_mhz=1815, max_sm_clock_mhz=2100, max_graphics_clock_mhz=2100),
        ]
        fake_owned = _FakeCtypesLib()
        with mock.patch.object(ctypes, "CDLL", return_value=fake_owned):
            owned_stab = crt.probe_gpu_clock_stability(settle_s=0.0, sleep_fn=lambda _s: None)
        self.assertTrue(owned_stab["stable"])
        self.assertEqual(fake_owned.shutdown_calls, 1)

        fb_ident = crt.GpuIdentity(2, ident.uuid, "RTX 3080", "0x249c10de", "00000000:02:00.0")
        caller_fb = _StubNvmlBackend([fb_ident, fb_ident], clean2)
        fb_res = crt.probe_gpu_clock_stability(
            gpu_index=0,
            settle_s=0.0,
            expected_uuid=ident.uuid,
            backend=caller_fb,
            sleep_fn=lambda _s: None,
            direct_probe_fn=lambda _i, _u: (_ for _ in ()).throw(crt.ClockRegimeError("ERR_NVML_HANDLE_FAILED", "lost")),
            enumerate_all_fn=lambda: [fb_ident],
        )
        self.assertFalse(caller_fb.closed)
        self.assertEqual(caller_fb.opened_indices, [2])
        self.assertEqual(fb_res["resolved_mode"], "XID79_PCI_BUS_ID_FALLBACK")

        wrong_fb_id = crt.GpuIdentity(2, "GPU-99999999-2222-3333-4444-555555555555", "RTX 3080", "0x249c10de", "00000000:02:00.0")
        self._expect_err(
            "ERR_UUID_MISMATCH",
            lambda: crt.probe_gpu_clock_stability(
                expected_uuid=ident.uuid,
                backend=_StubNvmlBackend([wrong_fb_id, fb_ident], clean2),
                sleep_fn=lambda _s: None,
                direct_probe_fn=lambda _i, _u: (_ for _ in ()).throw(crt.ClockRegimeError("ERR_NVML_HANDLE_FAILED", "lost")),
                enumerate_all_fn=lambda: [fb_ident],
            ),
        )
        wrong_fb_bus = crt.GpuIdentity(2, ident.uuid, "RTX 3080", "0x249c10de", "00000000:09:00.0")
        self._expect_err(
            "ERR_PCI_BUS_MISMATCH",
            lambda: crt.probe_gpu_clock_stability(
                expected_uuid=ident.uuid,
                backend=_StubNvmlBackend([wrong_fb_bus, fb_ident], clean2),
                sleep_fn=lambda _s: None,
                direct_probe_fn=lambda _i, _u: (_ for _ in ()).throw(crt.ClockRegimeError("ERR_NVML_HANDLE_FAILED", "lost")),
                enumerate_all_fn=lambda: [fb_ident],
            ),
        )
        self._expect_err(
            "ERR_GPU_IDENTITY",
            lambda: crt.probe_gpu_clock_stability(
                expected_uuid=ident.uuid,
                backend=_StubNvmlBackend(["bad-id", fb_ident], clean2),  # type: ignore[list-item]
                sleep_fn=lambda _s: None,
                direct_probe_fn=lambda _i, _u: (_ for _ in ()).throw(crt.ClockRegimeError("ERR_NVML_HANDLE_FAILED", "lost")),
                enumerate_all_fn=lambda: [fb_ident],
            ),
        )
        self._expect_err(
            "ERR_GPU_IDENTITY",
            lambda: crt.probe_gpu_clock_stability(
                backend=_StubNvmlBackend([ident, "bad-id"], clean2),  # type: ignore[list-item]
                sleep_fn=lambda _s: None,
            ),
        )
        err_s0 = self._expect_err(
            "ERR_SAMPLE_TYPE",
            lambda: crt.probe_gpu_clock_stability(
                backend=_StubNvmlBackend([ident, ident], ["bad-s0", clean2[1]]),  # type: ignore[list-item]
                sleep_fn=lambda _s: None,
            ),
        )
        self.assertIn("read_extended_sample", err_s0.message)
        err_s1 = self._expect_err(
            "ERR_SAMPLE_TYPE",
            lambda: crt.probe_gpu_clock_stability(
                backend=_StubNvmlBackend([ident, ident], [clean2[0], "bad-s1"]),  # type: ignore[list-item]
                sleep_fn=lambda _s: None,
            ),
        )
        self.assertIn("read_extended_sample", err_s1.message)
        self.assertFalse(crt._has_boost_collapse([0, 1800], Fraction(1, 4)))
        self.assertFalse(crt._has_boost_collapse([1800, 0], Fraction(1, 4)))

        with mock.patch.object(ctypes, "CDLL", return_value=_FakeCtypesLib(missing_symbol="nvmlDeviceGetComputeRunningProcesses_v2")):
            b_np = crt.CtypesReadOnlyNvmlBackend()
            b_np.open_device(0)
            self._expect_err("ERR_NVML_SYMBOL_MISSING", b_np.read_compute_running_processes)
            b_np.close_device()
        for bad_proc_kw in (
            {"rc_procs_cnt": 9},
            {"rc_procs_cnt": crt.NVML_ERROR_INSUFFICIENT_SIZE, "procs_override_cnt": 0},
            {"rc_procs_cnt": crt.NVML_ERROR_INSUFFICIENT_SIZE, "procs_override_cnt": 4097},
            {"rc_procs_list": 9, "procs_data": [(123, 4096)]},
        ):
            with mock.patch.object(ctypes, "CDLL", return_value=_FakeCtypesLib(**bad_proc_kw)):
                b_bp = crt.CtypesReadOnlyNvmlBackend()
                b_bp.open_device(0)
                self._expect_err("ERR_NVML_COMPUTE_PROCS_FAILED", b_bp.read_compute_running_processes)
                b_bp.close_device()

        pid_self = os.getpid()
        with mock.patch.object(ctypes, "CDLL", return_value=_FakeCtypesLib(procs_data=[(pid_self, 8 * 1024 * 1024)])), mock.patch.object(
            subprocess, "run", return_value=subprocess.CompletedProcess(["nvidia-smi"], 0, stdout=f"{pid_self}, python3, 8\n", stderr="")
        ):
            snap_self = crt.capture_live_readonly_nvml_snapshot(settle_s=0.0)
        self.assertEqual(snap_self["cuda_contexts_created"], 1)
        self.assertEqual(snap_self["vram_allocated_mib"], 8)

        with mock.patch.object(ctypes, "CDLL", return_value=_FakeCtypesLib(procs_data=[(pid_self, 4096)])), mock.patch.object(
            subprocess, "run", return_value=subprocess.CompletedProcess(["nvidia-smi"], 0, stdout="", stderr="")
        ):
            snap_small = crt.capture_live_readonly_nvml_snapshot(settle_s=0.0)
        self.assertEqual(snap_small["cuda_contexts_created"], 1)
        self.assertEqual(snap_small["vram_allocated_mib"], 1)

        with mock.patch.object(ctypes, "CDLL", return_value=_FakeCtypesLib()), mock.patch.object(
            subprocess, "run", return_value=subprocess.CompletedProcess(["nvidia-smi"], 0, stdout=f"{pid_self}, my,proc, 12\n", stderr="")
        ):
            snap_comma = crt.capture_live_readonly_nvml_snapshot(settle_s=0.0)
        self.assertEqual(snap_comma["cuda_contexts_created"], 1)
        self.assertEqual(snap_comma["vram_allocated_mib"], 12)

        with mock.patch.object(ctypes, "CDLL", return_value=_FakeCtypesLib()), mock.patch.object(
            subprocess, "run", return_value=subprocess.CompletedProcess(["nvidia-smi"], 0, stdout=f"{pid_self}, python3, [N/A]\n", stderr="")
        ):
            self._expect_err("ERR_NVIDIA_SMI_PARSE", lambda: crt.capture_live_readonly_nvml_snapshot(settle_s=0.0))

        with mock.patch.object(ctypes, "CDLL", return_value=_FakeCtypesLib(procs_data=[(pid_self, crt.UINT64_LIMIT - 1)])), mock.patch.object(
            subprocess, "run", return_value=subprocess.CompletedProcess(["nvidia-smi"], 0, stdout="", stderr="")
        ):
            self._expect_err("ERR_NVML_VRAM_UNAVAILABLE", lambda: crt.capture_live_readonly_nvml_snapshot(settle_s=0.0))

        with mock.patch.object(ctypes, "CDLL", return_value=_FakeCtypesLib()), mock.patch.object(
            subprocess, "run", return_value=subprocess.CompletedProcess(["nvidia-smi"], 0, stdout="999999, Xorg, [N/A]\n", stderr="")
        ):
            snap_other_na = crt.capture_live_readonly_nvml_snapshot(settle_s=0.0)
        self.assertEqual(snap_other_na["cuda_contexts_created"], 0)
        self.assertEqual(snap_other_na["vram_allocated_mib"], 0)
        self.assertEqual(snap_other_na["compute_apps_observed"], ["999999, Xorg, [N/A]"])

        with mock.patch.object(ctypes, "CDLL", return_value=_FakeCtypesLib()), mock.patch.object(
            subprocess, "run", return_value=subprocess.CompletedProcess(["nvidia-smi"], 0, stdout="", stderr="")
        ), mock.patch.object(crt.time, "sleep", return_value=None):
            snap_cap = crt.capture_live_readonly_nvml_snapshot(settle_s=crt.MAX_SETTLE_S)
            self.assertEqual(snap_cap["settle_s"], crt.MAX_SETTLE_S)
        self._expect_err("ERR_OUT_OF_RANGE", lambda: crt.capture_live_readonly_nvml_snapshot(settle_s=crt.MAX_SETTLE_S + 0.1))

        with mock.patch.object(ctypes, "CDLL", return_value=_FakeCtypesLib()), mock.patch.object(
            subprocess, "run", side_effect=subprocess.TimeoutExpired(["nvidia-smi"], 10)
        ):
            self._expect_err("ERR_NVIDIA_SMI_FAILED", lambda: crt.capture_live_readonly_nvml_snapshot(settle_s=0.0))
        with mock.patch.object(ctypes, "CDLL", return_value=_FakeCtypesLib()), mock.patch.object(
            subprocess, "run", return_value=subprocess.CompletedProcess(["nvidia-smi"], 1, stdout="", stderr="err")
        ):
            self._expect_err("ERR_NVIDIA_SMI_FAILED", lambda: crt.capture_live_readonly_nvml_snapshot(settle_s=0.0))
        with mock.patch.object(ctypes, "CDLL", return_value=_FakeCtypesLib()), mock.patch.object(
            subprocess, "run", return_value=subprocess.CompletedProcess(["nvidia-smi"], 0, stdout="bad_row\n", stderr="")
        ):
            self._expect_err("ERR_NVIDIA_SMI_PARSE", lambda: crt.capture_live_readonly_nvml_snapshot(settle_s=0.0))

        seq_uuids = iter([b"GPU-aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee", b"GPU-bbbbbbbb-bbbb-cccc-dddd-eeeeeeeeeeee"])
        fake_swap = _FakeCtypesLib()
        fake_swap.nvmlDeviceGetUUID._fn = lambda _dev, buf, _len: (setattr(buf, "value", next(seq_uuids)), 0)[1]  # type: ignore[attr-defined]
        with mock.patch.object(ctypes, "CDLL", return_value=fake_swap):
            self._expect_err("ERR_UUID_MISMATCH", lambda: crt.capture_live_readonly_nvml_snapshot(settle_s=0.0))

        seq_buses = iter([b"00000000:01:00.0", b"00000000:02:00.0"])
        fake_bus_swap = _FakeCtypesLib()
        fake_bus_swap.nvmlDeviceGetPciInfo_v3._fn = lambda _dev, out: (setattr(out._obj, "pciDeviceId", 0x249C10DE), setattr(out._obj, "busId", next(seq_buses)), 0)[2]  # type: ignore[attr-defined]
        with mock.patch.object(ctypes, "CDLL", return_value=fake_bus_swap):
            self._expect_err("ERR_PCI_BUS_MISMATCH", lambda: crt.capture_live_readonly_nvml_snapshot(settle_s=0.0))

        with mock.patch.object(subprocess, "run", side_effect=subprocess.TimeoutExpired(["nvidia-smi"], 10)):
            self._expect_err(
                "ERR_NVIDIA_SMI_FAILED",
                lambda: crt.resolve_gpu_target_with_xid79_fallback(
                    target_uuid=ident.uuid,
                    direct_probe_fn=lambda _i, _u: (_ for _ in ()).throw(crt.ClockRegimeError("ERR_NVML_HANDLE_FAILED", "lost")),
                ),
            )
        self._expect_err("ERR_GPU_IDENTITY", lambda: crt.resolve_gpu_target_with_xid79_fallback(direct_probe_fn=lambda _i, _u: "not-id"))  # type: ignore[arg-type,return-value]
        self._expect_err(
            "ERR_GPU_IDENTITY",
            lambda: crt.resolve_gpu_target_with_xid79_fallback(
                target_uuid=ident.uuid,
                direct_probe_fn=lambda _i, _u: (_ for _ in ()).throw(crt.ClockRegimeError("ERR_NVML_HANDLE_FAILED", "lost")),
                enumerate_all_fn=lambda: 123,  # type: ignore[arg-type,return-value]
            ),
        )
        self._expect_err(
            "ERR_GPU_IDENTITY",
            lambda: crt.resolve_gpu_target_with_xid79_fallback(
                target_uuid=ident.uuid,
                direct_probe_fn=lambda _i, _u: (_ for _ in ()).throw(crt.ClockRegimeError("ERR_NVML_HANDLE_FAILED", "lost")),
                enumerate_all_fn=lambda: ["bad"],  # type: ignore[list-item]
            ),
        )

        @ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.POINTER(ctypes.c_char), ctypes.c_uint)
        def _c_get_uuid(_dev: Any, out_buf: Any, buf_len: int) -> int:
            msg = b"GPU-11111111-2222-3333-4444-555555555555"
            ctypes.memmove(out_buf, msg, min(len(msg) + 1, buf_len))
            return 0

        raw_buf = ctypes.create_string_buffer(96)
        self.assertEqual(_c_get_uuid(None, raw_buf, 96), 0)
        self.assertEqual(raw_buf.value, b"GPU-11111111-2222-3333-4444-555555555555")

        hi_eq = iter([0, 1, 1, 1])
        m_eq = crt.HiLoHiJitterMeter(clock_ns_fn=_StubClockNs([100, 100, 200, 300]))
        val_eq, span_eq = m_eq.read_split_counter_36bit(lambda: next(hi_eq), lambda: 42)
        self.assertEqual(val_eq, (1 << 32) | 42)
        self.assertEqual(span_eq, 100)
        self.assertEqual(m_eq.rollover_rejections, 1)

        hi_r = iter([0, 1])
        m_reg = crt.HiLoHiJitterMeter(clock_ns_fn=_StubClockNs([1000, 500]))
        self._expect_err("ERR_NON_MONOTONIC_CLOCK", lambda: m_reg.read_split_counter_36bit(lambda: next(hi_r), lambda: 0))

        crt.HiLoHiJitterMeter(max_read_span_ns=crt.MAX_JITTER_SPAN_NS_LIMIT, max_retries=crt.MAX_JITTER_RETRIES_LIMIT)
        self._expect_err("ERR_OUT_OF_RANGE", lambda: crt.HiLoHiJitterMeter(max_read_span_ns=crt.MAX_JITTER_SPAN_NS_LIMIT + 1))
        self._expect_err("ERR_OUT_OF_RANGE", lambda: crt.HiLoHiJitterMeter(max_retries=crt.MAX_JITTER_RETRIES_LIMIT + 1))

        crt.RegisterWindowFirewall.validate_read_access(0, width_bytes=1)
        crt.RegisterWindowFirewall.validate_read_access(2, width_bytes=2)
        crt.RegisterWindowFirewall.validate_read_access(crt.NO_READ_WINDOW_END, width_bytes=8)
        crt.RegisterWindowFirewall.validate_read_access(crt.BAR0_SIZE_BYTES - 8, width_bytes=8)
        self._expect_err("ERR_INVALID_ARG", lambda: crt.RegisterWindowFirewall.validate_read_access(0, width_bytes=3))
        self._expect_err("ERR_REGISTER_UNALIGNED", lambda: crt.RegisterWindowFirewall.validate_read_access(0x4, width_bytes=8))
        self._expect_err("ERR_REGISTER_UNALIGNED", lambda: crt.RegisterWindowFirewall.validate_read_access(crt.NO_READ_WINDOW_START - 4, width_bytes=8))
        self._expect_err("ERR_REGISTER_NO_READ", lambda: crt.RegisterWindowFirewall.validate_read_access(crt.NO_READ_WINDOW_START, width_bytes=8))
        self._expect_err("ERR_REGISTER_NO_READ", lambda: crt.RegisterWindowFirewall.validate_read_access(crt.NO_READ_WINDOW_END - 8, width_bytes=8))
        self._expect_err("ERR_OUT_OF_RANGE", lambda: crt.RegisterWindowFirewall.validate_read_access(crt.BAR0_SIZE_BYTES - 4, width_bytes=8))

        self.assertEqual(crt.parse_decimal_uint("9" * crt.MAX_DECIMAL_UINT_DIGITS), int("9" * crt.MAX_DECIMAL_UINT_DIGITS))
        self._expect_err("ERR_INVALID_DECIMAL", lambda: crt.parse_decimal_uint("9" * (crt.MAX_DECIMAL_UINT_DIGITS + 1)))
        self._expect_err("ERR_INVALID_DECIMAL", lambda: crt.parse_decimal_uint("1" * 5000))
        self._expect_err("ERR_JSON_SERIALIZATION", lambda: crt.canonical_json_bytes({"x": float("nan")}))
        self._expect_err("ERR_JSON_SERIALIZATION", lambda: crt.canonical_json_bytes({"x": object()}))

        vacuous_idle = [
            crt.NvmlSample(0.0, 20.0, 50, sm_clock_mhz=210, pstate=-1, graphics_clock_mhz=210, max_sm_clock_mhz=2100, max_graphics_clock_mhz=2100, throttle_reasons_mask=crt.THROTTLE_GPU_IDLE),
            crt.NvmlSample(0.3, 80.0, 65, sm_clock_mhz=1800, pstate=-1, graphics_clock_mhz=1800, max_sm_clock_mhz=2100, max_graphics_clock_mhz=2100, throttle_reasons_mask=0),
        ]
        self.assertEqual(crt.classify_benchmark_clock_regime(vacuous_idle)["benchmark_clock_regime"], "TELEMETRY_INCOMPLETE")
        single_clean = [clean2[0]]
        single_res = crt.classify_benchmark_clock_regime(single_clean)
        self.assertEqual(single_res["benchmark_clock_regime"], "TELEMETRY_INCOMPLETE")
        self.assertFalse(single_res["is_benchmark_valid"])
        self.assertIn("INSUFFICIENT_SAMPLES", single_res["flags"])

    def test_09_mixed_idle_active_max_gr_zero_and_direct_gpu_index_validation(self) -> None:
        ident0 = crt.GpuIdentity(0, "GPU-11111111-2222-3333-4444-555555555555", "RTX 3080", "0x249c10de", "00000000:01:00.0")
        ident1 = crt.GpuIdentity(1, "GPU-22222222-2222-3333-4444-555555555555", "RTX 3080", "0x249c10de", "00000000:02:00.0")

        mixed_p0 = [
            crt.NvmlSample(0.0, 80.0, 65, sm_clock_mhz=1800, pstate=0, graphics_clock_mhz=1800, max_sm_clock_mhz=2100, max_graphics_clock_mhz=2100, throttle_reasons_mask=0),
            crt.NvmlSample(0.3, 25.0, 50, sm_clock_mhz=1800, pstate=0, graphics_clock_mhz=1800, max_sm_clock_mhz=2100, max_graphics_clock_mhz=2100, throttle_reasons_mask=crt.THROTTLE_GPU_IDLE),
        ]
        mixed_p0_rev = [
            crt.NvmlSample(0.0, 25.0, 50, sm_clock_mhz=1800, pstate=0, graphics_clock_mhz=1800, max_sm_clock_mhz=2100, max_graphics_clock_mhz=2100, throttle_reasons_mask=crt.THROTTLE_GPU_IDLE),
            crt.NvmlSample(0.3, 80.0, 65, sm_clock_mhz=1800, pstate=0, graphics_clock_mhz=1800, max_sm_clock_mhz=2100, max_graphics_clock_mhz=2100, throttle_reasons_mask=0),
        ]
        mixed_p0_p8 = [
            crt.NvmlSample(0.0, 80.0, 65, sm_clock_mhz=1800, pstate=0, graphics_clock_mhz=1800, max_sm_clock_mhz=2100, max_graphics_clock_mhz=2100, throttle_reasons_mask=0),
            crt.NvmlSample(0.3, 20.0, 50, sm_clock_mhz=210, pstate=8, graphics_clock_mhz=210, max_sm_clock_mhz=2100, max_graphics_clock_mhz=2100, throttle_reasons_mask=crt.THROTTLE_GPU_IDLE),
        ]
        mixed_p8_p0 = [
            crt.NvmlSample(0.0, 20.0, 50, sm_clock_mhz=210, pstate=8, graphics_clock_mhz=210, max_sm_clock_mhz=2100, max_graphics_clock_mhz=2100, throttle_reasons_mask=crt.THROTTLE_GPU_IDLE),
            crt.NvmlSample(0.3, 80.0, 65, sm_clock_mhz=1800, pstate=0, graphics_clock_mhz=1800, max_sm_clock_mhz=2100, max_graphics_clock_mhz=2100, throttle_reasons_mask=0),
        ]
        mixed_p8_mask = [
            crt.NvmlSample(0.0, 20.0, 50, sm_clock_mhz=210, pstate=8, graphics_clock_mhz=210, max_sm_clock_mhz=2100, max_graphics_clock_mhz=2100, throttle_reasons_mask=0),
            crt.NvmlSample(0.3, 20.0, 50, sm_clock_mhz=210, pstate=8, graphics_clock_mhz=210, max_sm_clock_mhz=2100, max_graphics_clock_mhz=2100, throttle_reasons_mask=crt.THROTTLE_GPU_IDLE),
        ]
        for seq in (mixed_p0, mixed_p0_rev, mixed_p0_p8, mixed_p8_p0, mixed_p8_mask):
            reg_m = crt.classify_benchmark_clock_regime(seq)
            self.assertEqual(reg_m["benchmark_clock_regime"], "MIXED_IDLE_ACTIVE")
            self.assertEqual(reg_m["benchmark_clock_regime_alias"], "UNSTABLE_IDLE_TRANSITION")
            self.assertFalse(reg_m["is_benchmark_valid"])
            self.assertIn("MIXED_IDLE_ACTIVE", reg_m["flags"])
            stab_m = crt.probe_gpu_clock_stability(allow_idle=True, backend=_StubNvmlBackend([ident0, ident0], seq), sleep_fn=lambda _s: None)
            self.assertFalse(stab_m["stable"])
            self.assertEqual(stab_m["status"], "UNSTABLE_IDLE_TRANSITION")

        bad_max_gr = [
            crt.NvmlSample(0.0, 80.0, 65, sm_clock_mhz=1800, pstate=0, graphics_clock_mhz=135, max_sm_clock_mhz=2100, max_graphics_clock_mhz=0, throttle_reasons_mask=0),
            crt.NvmlSample(0.3, 80.0, 65, sm_clock_mhz=1800, pstate=0, graphics_clock_mhz=135, max_sm_clock_mhz=2100, max_graphics_clock_mhz=0, throttle_reasons_mask=0),
        ]
        reg_gr0 = crt.classify_benchmark_clock_regime(bad_max_gr)
        self.assertEqual(reg_gr0["benchmark_clock_regime"], "TELEMETRY_INCOMPLETE")
        self.assertEqual(reg_gr0["benchmark_clock_regime_alias"], "INDETERMINATE")
        self.assertFalse(reg_gr0["is_benchmark_valid"])
        self.assertIn("max_graphics_clock_mhz", reg_gr0["missing_fields"])
        stab_gr0 = crt.probe_gpu_clock_stability(backend=_StubNvmlBackend([ident0, ident0], bad_max_gr), sleep_fn=lambda _s: None)
        self.assertFalse(stab_gr0["stable"])
        self.assertEqual(stab_gr0["status"], "UNSTABLE_TELEMETRY_INCOMPLETE")

        partial_max_gr = [
            crt.NvmlSample(0.0, 80.0, 65, sm_clock_mhz=1800, pstate=0, graphics_clock_mhz=1800, max_sm_clock_mhz=2100, max_graphics_clock_mhz=0, throttle_reasons_mask=0),
            crt.NvmlSample(0.3, 80.0, 65, sm_clock_mhz=1800, pstate=0, graphics_clock_mhz=1800, max_sm_clock_mhz=2100, max_graphics_clock_mhz=2100, throttle_reasons_mask=0),
        ]
        self.assertEqual(crt.classify_benchmark_clock_regime(partial_max_gr)["benchmark_clock_regime"], "TELEMETRY_INCOMPLETE")

        app_clamp_gr0 = [
            crt.NvmlSample(0.0, 60.0, 55, sm_clock_mhz=2100, pstate=0, graphics_clock_mhz=135, max_sm_clock_mhz=2100, max_graphics_clock_mhz=0, throttle_reasons_mask=crt.THROTTLE_APPLICATIONS_CLOCKS_SETTING),
            crt.NvmlSample(0.3, 60.0, 55, sm_clock_mhz=2100, pstate=0, graphics_clock_mhz=135, max_sm_clock_mhz=2100, max_graphics_clock_mhz=0, throttle_reasons_mask=crt.THROTTLE_APPLICATIONS_CLOCKS_SETTING),
        ]
        reg_app_gr0 = crt.classify_benchmark_clock_regime(app_clamp_gr0)
        self.assertEqual(reg_app_gr0["benchmark_clock_regime"], "EXTERNAL_CLOCK_CLAMP")
        self.assertIn("max_graphics_clock_mhz", reg_app_gr0["missing_fields"])

        with mock.patch.object(ctypes, "CDLL", return_value=_FakeCtypesLib()):
            pre_b1 = crt.CtypesReadOnlyNvmlBackend()
            pre_b1.open_device(1)
            self._expect_err(
                "ERR_GPU_INDEX_MISMATCH",
                lambda: crt.probe_gpu_clock_stability(gpu_index=0, settle_s=0.0, backend=pre_b1, sleep_fn=lambda _s: None),
            )
            self.assertTrue(pre_b1._initialized)
            pre_b1.close_device()

            pre_b0 = crt.CtypesReadOnlyNvmlBackend()
            pre_b0.open_device(0)
            ok_pre0 = crt.probe_gpu_clock_stability(gpu_index=0, settle_s=0.0, backend=pre_b0, sleep_fn=lambda _s: None)
            self.assertTrue(ok_pre0["stable"])
            self.assertEqual(ok_pre0["status"], "STABLE_ACTIVE")
            self.assertEqual(ok_pre0["identity"]["gpu_index"], 0)
            pre_b0.close_device()

        self._expect_err(
            "ERR_GPU_INDEX_MISMATCH",
            lambda: crt.resolve_gpu_target_with_xid79_fallback(target_index=0, direct_probe_fn=lambda _i, _u: ident1),
        )
        self._expect_err(
            "ERR_GPU_INDEX_MISMATCH",
            lambda: crt.probe_gpu_clock_stability(
                gpu_index=0,
                backend=_StubNvmlBackend([ident0, ident1], [
                    crt.NvmlSample(0.0, 80.0, 65, sm_clock_mhz=1800, pstate=0, graphics_clock_mhz=1800, max_sm_clock_mhz=2100, max_graphics_clock_mhz=2100),
                    crt.NvmlSample(0.3, 80.0, 65, sm_clock_mhz=1800, pstate=0, graphics_clock_mhz=1800, max_sm_clock_mhz=2100, max_graphics_clock_mhz=2100),
                ]),
                sleep_fn=lambda _s: None,
            ),
        )


if __name__ == "__main__":
    unittest.main()
