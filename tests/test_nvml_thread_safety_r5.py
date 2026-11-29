"""Unit and negative-control tests for NVML shutdown thread-safety and ISA -1 / u <= 128 guards."""

from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path
import subprocess
import sys
import threading
import unittest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from silisense.errors import HardwareExitCode
from silisense.nvml_profiler import ENERGY_CONTROL_TAG, ENERGY_DISCLAIMER
from silisense.nvml_thread_guard import (
    ISA_METRIC_UNEXECUTED_SENTINEL,
    MADDUBS_RC_OK,
    MADDUBS_RC_U8_SAT_OVERFLOW,
    MADDUBS_SAFE_U_MAX,
    NVML_THREAD_GUARD_SCHEMA,
    CtypesGuardedNvmlBackend,
    NvmlThreadGuardError,
    ThreadSafeNvmlMonitor,
    check_maddubs_u8_domain,
    compute_retry_join_timeout_s,
    main as guard_main,
    prove_maddubs_u128_ceiling_exact,
    require_maddubs_u8_domain,
    run_nvml_thread_guard_selftest,
    validate_cpu_features,
    validate_isa_gated_metrics,
    validate_thread_safe_nvml_summary,
    validate_u128_overflow_telemetry,
)


class _StubClock:
    def __init__(self, times: list[float]) -> None:
        self._times = list(times)
        self._idx = 0

    def __call__(self) -> float:
        val = self._times[min(self._idx, len(self._times) - 1)]
        self._idx += 1
        return val


class _StubGuardedBackend:
    def __init__(
        self,
        *,
        power_mw: int | None = 78_170,
        temp_c: int | None = 72,
        throttle_mask: int | None = 0x404,
        open_exc: Exception | None = None,
        shutdown_exc: Exception | None = None,
        poll_event: threading.Event | None = None,
        min_polls_signal: int = 0,
    ) -> None:
        self.power_mw = power_mw
        self.temp_c = temp_c
        self.throttle_mask = throttle_mask
        self.open_exc = open_exc
        self.shutdown_exc = shutdown_exc
        self._poll_event = poll_event
        self._min_polls_signal = min_polls_signal
        self.init_calls = 0
        self.open_calls = 0
        self.poll_calls = 0
        self.shutdown_calls = 0
        self._lock = threading.Lock()

    def init(self) -> None:
        self.init_calls += 1

    def open_device(self, device_index: int) -> None:
        _ = device_index
        self.open_calls += 1
        if self.open_exc is not None:
            raise self.open_exc

    def poll_once(self) -> tuple[int | None, int | None, int | None]:
        with self._lock:
            self.poll_calls += 1
            if self._poll_event is not None and self.poll_calls >= self._min_polls_signal:
                self._poll_event.set()
        return (self.power_mw, self.temp_c, self.throttle_mask)

    def shutdown(self) -> None:
        self.shutdown_calls += 1
        if self.shutdown_exc is not None:
            raise self.shutdown_exc


class _ReleaseOnFirstJoinThread(threading.Thread):
    """Real OS thread that stays alive through join #1 and exits cleanly on join #2."""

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


def _full_isa_features() -> dict[str, int]:
    return {"avx2": 1, "avx512f": 1, "avx512bw": 1, "avx512vl": 1, "avx512vnni": 1}


def _full_u128_telemetry() -> dict[str, int]:
    return {
        "u128_rc": 0,
        "u128_scalar": -32768,
        "u128_avx2": -32768,
        "u128_avx512bw": -32768,
        "u128_vnni": -32768,
        "u129_guard_rc": -2,
        "u129_avx2_guarded_rc": -2,
        "u129_bw_guarded_rc": -2,
        "u129_scalar": -33024,
        "u129_avx2_raw_maddubs": -32768,
        "u129_raw_maddubs": -32768,
        "u129_vnni": -33024,
        "full_u8_avx2_drift_vecs": 253,
        "full_u8_bw_drift_vecs": 253,
        "full_u8_vnni_drift_vecs": 0,
    }


class TestNvmlThreadSafetyAndIsaSentinelR5(unittest.TestCase):
    def assertGuardError(self, code: str, fn, *args, **kwargs) -> NvmlThreadGuardError:
        with self.assertRaises(NvmlThreadGuardError) as ctx:
            fn(*args, **kwargs)
        self.assertEqual(ctx.exception.code, code)
        return ctx.exception

    def test_01_live_thread_lifecycle_lock_and_clean_shutdown(self) -> None:
        enough_polls = threading.Event()
        backend = _StubGuardedBackend(
            power_mw=78_000,
            temp_c=74,
            throttle_mask=0x404,
            poll_event=enough_polls,
            min_polls_signal=12,
        )
        clk = _StubClock([100.0, 100.2])
        with ThreadSafeNvmlMonitor(
            device_index=0,
            sample_hz=500.0,
            backend=backend,
            clock_fn=clk,
            min_samples=10,
            min_hz=50.0,
            max_hz=1000.0,
            join_timeout_s=1.0,
        ) as mon:
            self.assertTrue(enough_polls.wait(timeout=3.0))
            # Calling summary() prior to __exit__ MUST fail closed under Lock
            self.assertGuardError("ERR_NVML_PRE_EXIT_SUMMARY", mon.summary, 100)

        self.assertEqual(backend.init_calls, 1)
        self.assertEqual(backend.open_calls, 1)
        self.assertEqual(backend.shutdown_calls, 1)
        rep = mon.summary(tokens=2000)
        self.assertEqual(rep["schema"], NVML_THREAD_GUARD_SCHEMA)
        self.assertEqual(rep["energy_power_status"], ENERGY_CONTROL_TAG)
        self.assertEqual(rep["energy_disclaimer"], ENERGY_DISCLAIMER)
        self.assertTrue(rep["thread_stopped"])
        self.assertTrue(rep["shutdown_ok"])
        self.assertFalse(rep["shutdown_deferred_thread_alive"])
        self.assertEqual(rep["throttle_reasons_mask"], 0x404)
        self.assertEqual(rep["unknown_throttle_bits"], 0)
        self.assertTrue(rep["telemetry_complete"])
        validate_thread_safe_nvml_summary(rep, max_hz=1000.0)

    def test_02_hung_poll_thread_blocks_nvml_shutdown_and_fails_validation(self) -> None:
        hung_started = threading.Event()
        hung_gate = threading.Event()
        backend = _StubGuardedBackend()
        mon = ThreadSafeNvmlMonitor(
            backend=backend,
            clock_fn=_StubClock([51.0]),
            join_timeout_s=0.01,
            retry_join_cap_s=0.05,
        )
        mon._nvml_inited = True
        mon.t_start = 50.0
        mon.samples_mw = [70_000] * 100
        mon.temps_c = [66] * 100

        def _hung_worker() -> None:
            hung_started.set()
            hung_gate.wait(timeout=5.0)

        mon._thread = threading.Thread(target=_hung_worker, daemon=True)
        mon._thread.start()
        self.assertTrue(hung_started.wait(timeout=2.0))
        try:
            mon.__exit__(None, None, None)
            # CRITICAL INVARIANT: nvmlShutdown() MUST NOT execute while poll thread is alive!
            self.assertEqual(backend.shutdown_calls, 0)
            self.assertTrue(mon._nvml_inited)
            rep = mon.summary(tokens=500)
            self.assertFalse(rep["thread_stopped"])
            self.assertFalse(rep["shutdown_ok"])
            self.assertTrue(rep["shutdown_deferred_thread_alive"])
            self.assertEqual(rep["join_attempts"], 2)
            self.assertFalse(rep["telemetry_complete"])
            self.assertGuardError("ERR_NVML_THREAD_ALIVE", validate_thread_safe_nvml_summary, rep)
        finally:
            hung_gate.set()
            mon._thread.join(timeout=2.0)

    def test_03_retry_join_recovers_and_completes_shutdown_once(self) -> None:
        self.assertAlmostEqual(compute_retry_join_timeout_s(0.02), 0.05)
        self.assertAlmostEqual(compute_retry_join_timeout_s(1.0), 1.5)
        self.assertAlmostEqual(compute_retry_join_timeout_s(2.5), 3.0)

        started_evt = threading.Event()
        release_evt = threading.Event()
        backend = _StubGuardedBackend()
        mon = ThreadSafeNvmlMonitor(
            backend=backend,
            clock_fn=_StubClock([21.0]),
            join_timeout_s=0.01,
            retry_join_cap_s=0.5,
        )
        mon._nvml_inited = True
        mon.t_start = 20.0
        mon.samples_mw = [72_000] * 100
        mon.temps_c = [69] * 100
        mon._thread = _ReleaseOnFirstJoinThread(started_evt, release_evt)
        mon._thread.start()
        self.assertTrue(started_evt.wait(timeout=2.0))
        try:
            mon.__exit__(None, None, None)
        finally:
            release_evt.set()
            mon._thread.join(timeout=2.0)

        self.assertEqual(backend.shutdown_calls, 1)
        self.assertFalse(mon._nvml_inited)
        rep = mon.summary(tokens=800)
        self.assertEqual(rep["join_attempts"], 2)
        self.assertTrue(rep["thread_stopped"])
        self.assertTrue(rep["shutdown_ok"])
        self.assertFalse(rep["shutdown_deferred_thread_alive"])
        self.assertTrue(rep["telemetry_complete"])
        validate_thread_safe_nvml_summary(rep)

    def test_04_enter_failure_cleanup_getter_failures_and_validator_bounds(self) -> None:
        bad_open_backend = _StubGuardedBackend(open_exc=RuntimeError("open failed"))
        with self.assertRaises(RuntimeError):
            with ThreadSafeNvmlMonitor(backend=bad_open_backend, clock_fn=_StubClock([0.0, 1.0])):
                pass
        self.assertEqual(bad_open_backend.init_calls, 1)
        self.assertEqual(bad_open_backend.shutdown_calls, 1)

        # Unknown throttle bit, getter failure, Hz/duration/temp/disclaimer/SHA tamper rejections
        backend = _StubGuardedBackend()
        mon = ThreadSafeNvmlMonitor(backend=backend, clock_fn=_StubClock([11.0]))
        mon._nvml_inited = True
        mon.t_start = 10.0
        mon.samples_mw = [70_000] * 100
        mon.temps_c = [65] * 100
        mon.throttle_or_mask = 0x0
        mon.__exit__(None, None, None)
        valid = mon.summary(tokens=100)
        validate_thread_safe_nvml_summary(valid)

        # Strict bool rejection
        self.assertGuardError("ERR_GUARD_INVALID_ARG", ThreadSafeNvmlMonitor, device_index=True)
        self.assertGuardError("ERR_GUARD_INVALID_ARG", ThreadSafeNvmlMonitor, min_samples=True)
        self.assertGuardError("ERR_GUARD_INVALID_ARG", mon.summary, True)

        for code, patch in (
            ("ERR_NVML_STATUS_TAG", {"energy_power_status": "CONTROLLED_LAB"}),
            ("ERR_NVML_DISCLAIMER", {"energy_disclaimer": "altered"}),
            ("ERR_NVML_SHUTDOWN_INCOMPLETE", {"shutdown_ok": False}),
            ("ERR_NVML_SHUTDOWN_INCOMPLETE", {"shutdown_deferred_thread_alive": True}),
            ("ERR_NVML_TELEMETRY_INCOMPLETE", {"telemetry_complete": False}),
            ("ERR_NVML_GETTER_FAIL", {"power_getter_fails": 1}),
            ("ERR_NVML_UNKNOWN_THROTTLE", {"throttle_reasons_mask": 0x800}),
            ("ERR_NVML_UNKNOWN_THROTTLE", {"unknown_throttle_bits": 1 << 12}),
            ("ERR_NVML_HZ_BOUNDS", {"nvml_hz": 12.0}),
            ("ERR_NVML_HZ_BOUNDS", {"nvml_hz": 650.0}),
            ("ERR_NVML_DURATION_BOUNDS", {"duration_s": 90_000.0}),
            ("ERR_NVML_TEMP_BOUNDS", {"peak_temp_c": 120.0}),
            ("ERR_NVML_SHA_MISMATCH", {"summary_sha256": "0" * 64}),
        ):
            err = self.assertGuardError(code, validate_thread_safe_nvml_summary, {**valid, **patch})
            if code == "ERR_NVML_TEMP_BOUNDS":
                self.assertEqual(err.exit_code, HardwareExitCode.THERMAL_STOP)

        # Unknown throttle bit captured during monitor run forces telemetry_complete=False
        mon_unk = ThreadSafeNvmlMonitor(backend=_StubGuardedBackend(), clock_fn=_StubClock([2.0]))
        mon_unk._nvml_inited = True
        mon_unk.t_start = 1.0
        mon_unk.samples_mw = [60_000] * 100
        mon_unk.temps_c = [60] * 100
        mon_unk.throttle_or_mask = 1 << 63
        mon_unk.__exit__(None, None, None)
        unk_rep = mon_unk.summary(tokens=50)
        self.assertFalse(unk_rep["telemetry_complete"])
        self.assertEqual(unk_rep["unknown_throttle_bits"], 1 << 63)

    def test_05_maddubs_u128_exact_ceiling_and_domain_guard(self) -> None:
        proof = prove_maddubs_u128_ceiling_exact()
        self.assertEqual(proof["u_safe_max"], MADDUBS_SAFE_U_MAX)
        self.assertEqual(proof["u128_worst_neg"], -32768)
        self.assertEqual(proof["u128_worst_pos"], 32512)
        self.assertEqual(proof["u129_worst_neg_exact"], -33024)
        self.assertEqual(proof["u129_worst_neg_sat"], -32768)
        self.assertEqual(proof["u129_saturation_drift"], 256)

        ok_res = check_maddubs_u8_domain([0, 1, 64, 127, 128])
        self.assertEqual(ok_res["rc"], MADDUBS_RC_OK)
        self.assertTrue(ok_res["safe"])
        self.assertEqual(ok_res["max_u"], 128)
        self.assertIsNone(ok_res["first_overflow_index"])
        self.assertEqual(require_maddubs_u8_domain([0, 128])["rc"], MADDUBS_RC_OK)

        bad_res = check_maddubs_u8_domain([0, 128, 129, 255])
        self.assertEqual(bad_res["rc"], MADDUBS_RC_U8_SAT_OVERFLOW)
        self.assertFalse(bad_res["safe"])
        self.assertEqual(bad_res["first_overflow_index"], 2)
        self.assertEqual(bad_res["first_overflow_value"], 129)
        self.assertGuardError("ERR_U8_SAT_OVERFLOW", require_maddubs_u8_domain, [128, 129])

        # Malformed arguments fail closed
        self.assertGuardError("ERR_MADDUBS_BAD_ARG", check_maddubs_u8_domain, [])
        self.assertGuardError("ERR_MADDUBS_BAD_ARG", check_maddubs_u8_domain, "128")  # type: ignore[arg-type]
        self.assertGuardError("ERR_MADDUBS_OUT_OF_U8", check_maddubs_u8_domain, [True])
        self.assertGuardError("ERR_MADDUBS_OUT_OF_U8", check_maddubs_u8_domain, [-1])
        self.assertGuardError("ERR_MADDUBS_OUT_OF_U8", check_maddubs_u8_domain, [256])

    def test_06_isa_minus_one_sentinel_and_feature_hierarchy(self) -> None:
        full_feats = _full_isa_features()
        self.assertEqual(validate_cpu_features(full_feats, require_features=("avx2", "avx512vnni")), full_feats)

        # Hierarchy and type checks
        self.assertGuardError("ERR_ISA_BAD_FLAG", validate_cpu_features, {**full_feats, "avx2": True})
        self.assertGuardError("ERR_ISA_BAD_FLAG", validate_cpu_features, {**full_feats, "avx2": 2})
        self.assertGuardError("ERR_ISA_UNKNOWN_KEY", validate_cpu_features, {**full_feats, "neon": 1})
        self.assertGuardError(
            "ERR_ISA_HIERARCHY",
            validate_cpu_features,
            {"avx2": 1, "avx512f": 0, "avx512bw": 1, "avx512vl": 0, "avx512vnni": 0},
        )
        self.assertGuardError(
            "ERR_ISA_HIERARCHY",
            validate_cpu_features,
            {"avx2": 0, "avx512f": 1, "avx512bw": 1, "avx512vl": 1, "avx512vnni": 0},
        )

        # AVX2-only host: AVX2=0 err passes, AVX-512BW/VNNI MUST be -1 sentinel
        avx2_only = {"avx2": 1, "avx512f": 0, "avx512bw": 0, "avx512vl": 0, "avx512vnni": 0}
        binding = {
            "split_avx2_max_err": "avx2",
            "split_512bw_max_err": "avx512bw",
            "split_512vnni_max_err": "avx512vnni",
        }
        good_metrics = {
            "split_avx2_max_err": 0,
            "split_512bw_max_err": ISA_METRIC_UNEXECUTED_SENTINEL,
            "split_512vnni_max_err": ISA_METRIC_UNEXECUTED_SENTINEL,
        }
        self.assertEqual(validate_isa_gated_metrics(avx2_only, good_metrics, binding), good_metrics)

        # Spoofed 0 on unexecuted ISA MUST fail closed
        self.assertGuardError(
            "ERR_ISA_UNEXECUTED_ZERO_SPOOF",
            validate_isa_gated_metrics,
            avx2_only,
            {**good_metrics, "split_512bw_max_err": 0},
            binding,
        )
        # Positive value on unexecuted ISA MUST fail closed
        self.assertGuardError(
            "ERR_ISA_UNEXECUTED_NON_SENTINEL",
            validate_isa_gated_metrics,
            avx2_only,
            {**good_metrics, "split_512vnni_max_err": 5},
            binding,
        )
        # Leaked -1 sentinel on executed ISA MUST fail closed
        self.assertGuardError(
            "ERR_ISA_EXECUTED_SENTINEL_LEAK",
            validate_isa_gated_metrics,
            avx2_only,
            {**good_metrics, "split_avx2_max_err": -1},
            binding,
        )
        # Non-zero error on executed ISA when max_allowed_error=0 MUST fail closed
        self.assertGuardError(
            "ERR_ISA_PARITY_DRIFT",
            validate_isa_gated_metrics,
            avx2_only,
            {**good_metrics, "split_avx2_max_err": 1},
            binding,
            max_allowed_error=0,
        )
        # Missing required feature fails closed
        self.assertGuardError(
            "ERR_ISA_REQUIRED_MISSING",
            validate_cpu_features,
            avx2_only,
            require_features=("avx512vnni",),
        )

    def test_07_u128_overflow_telemetry_contract_across_isa_tiers(self) -> None:
        # 1. Full AVX-512VNNI host
        res_full = validate_u128_overflow_telemetry(_full_isa_features(), _full_u128_telemetry())
        self.assertTrue(res_full["passed"])
        self.assertEqual(res_full["unexecuted_isas"], [])

        # 2. AVX-512BW non-VNNI host (VNNI fields strictly -1)
        bw_only = {"avx2": 1, "avx512f": 1, "avx512bw": 1, "avx512vl": 1, "avx512vnni": 0}
        bw_tel = {
            **_full_u128_telemetry(),
            "u128_vnni": -1,
            "u129_vnni": -1,
            "full_u8_vnni_drift_vecs": -1,
        }
        res_bw = validate_u128_overflow_telemetry(bw_only, bw_tel)
        self.assertEqual(res_bw["unexecuted_isas"], ["avx512vnni"])

        # 3. Scalar-only host (all SIMD fields strictly -1)
        scalar_only = {"avx2": 0, "avx512f": 0, "avx512bw": 0, "avx512vl": 0, "avx512vnni": 0}
        scalar_tel = {
            "u128_rc": 0,
            "u128_scalar": -32768,
            "u128_avx2": -1,
            "u128_avx512bw": -1,
            "u128_vnni": -1,
            "u129_guard_rc": -2,
            "u129_avx2_guarded_rc": -1,
            "u129_bw_guarded_rc": -1,
            "u129_scalar": -33024,
            "u129_avx2_raw_maddubs": -1,
            "u129_raw_maddubs": -1,
            "u129_vnni": -1,
            "full_u8_avx2_drift_vecs": -1,
            "full_u8_bw_drift_vecs": -1,
            "full_u8_vnni_drift_vecs": -1,
        }
        res_sc = validate_u128_overflow_telemetry(scalar_only, scalar_tel)
        self.assertEqual(res_sc["executed_isas"], [])

        # Negative controls: guard bypass, false rejection, spoofed 0, leaked -1, missing drift
        self.assertGuardError(
            "ERR_U128_CONTRACT_MISMATCH",
            validate_u128_overflow_telemetry,
            _full_isa_features(),
            {**_full_u128_telemetry(), "u129_guard_rc": 0},
        )
        self.assertGuardError(
            "ERR_U128_CONTRACT_MISMATCH",
            validate_u128_overflow_telemetry,
            _full_isa_features(),
            {**_full_u128_telemetry(), "u128_rc": -2},
        )
        self.assertGuardError(
            "ERR_ISA_UNEXECUTED_ZERO_SPOOF",
            validate_u128_overflow_telemetry,
            bw_only,
            {**bw_tel, "full_u8_vnni_drift_vecs": 0},
        )
        self.assertGuardError(
            "ERR_ISA_EXECUTED_SENTINEL_LEAK",
            validate_u128_overflow_telemetry,
            _full_isa_features(),
            {**_full_u128_telemetry(), "u129_vnni": -1},
        )
        self.assertGuardError(
            "ERR_U128_DRIFT_MISSING",
            validate_u128_overflow_telemetry,
            _full_isa_features(),
            {**_full_u128_telemetry(), "full_u8_avx2_drift_vecs": 0},
        )
        self.assertGuardError(
            "ERR_U128_CONTRACT_MISMATCH",
            validate_u128_overflow_telemetry,
            _full_isa_features(),
            {**_full_u128_telemetry(), "full_u8_vnni_drift_vecs": 1},
        )

    def test_08_selftest_deterministic_and_missing_nvml_lib_fail_closed(self) -> None:
        r1 = run_nvml_thread_guard_selftest()
        r2 = run_nvml_thread_guard_selftest()
        self.assertTrue(r1["passed"])
        self.assertEqual(r1, r2)

        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = guard_main(["--self-test", "--json"])
        self.assertEqual(rc, 0)
        self.assertEqual(json.loads(buf.getvalue()), r1)

        proc = subprocess.run(
            [sys.executable, "-I", "-B", str(REPO_ROOT / "silisense" / "nvml_thread_guard.py"), "--self-test", "--json"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(json.loads(proc.stdout), r1)

        # Missing NVML shared library fails closed cleanly without touching live hardware
        self.assertGuardError(
            "ERR_NVML_LIBRARY_LOAD",
            CtypesGuardedNvmlBackend(("libnonexistent_nvml_guard_test.so",)).init,
        )


if __name__ == "__main__":
    unittest.main()
