# NVML Thread-Safe Shutdown Guard & ISA `-1` Sentinel / `u <= 128` Overflow Contract (`silisense.nvml_thread_guard`)

`silisense.nvml_thread_guard` provides two fail-closed silicon-telemetry safety contracts implemented in pure Python 3 stdlib (zero PyTorch, zero NumPy, zero bare `assert`s, zero live sensor/GPU opens during unit tests or `--self-test`):

1. **Thread-Safe NVML Shutdown Guard (`ThreadSafeNvmlMonitor` & `validate_thread_safe_nvml_summary`)**
2. **ISA Feature `-1` Unexecuted Sentinel & `u <= 128` `VPMADDUBSW` Overflow Telemetry Contract (`validate_cpu_features`, `validate_isa_gated_metrics`, `check_maddubs_u8_domain`, `validate_u128_overflow_telemetry`)**

---

## 1. Thread-Safe NVML Lifecycle & Pre-`nvmlShutdown()` `not thread.is_alive()` Invariant

Background NVML polling threads call into native `libnvidia-ml.so.1` getters (`nvmlDeviceGetPowerUsage`, `nvmlDeviceGetTemperature`, `nvmlDeviceGetCurrentClocksThrottleReasons`). Calling `nvmlShutdown()` while a polling thread is still blocked inside or re-entering a native NVML ioctl can trigger use-after-shutdown faults.

`ThreadSafeNvmlMonitor` enforces four hard invariants:

- **Lock-Synchronized Shared State:** All sample appends, getter failure counters, throttle OR-mask updates, lifecycle flags, and `summary()` reads are protected by an internal `threading.Lock`.
- **Two-Stage Retry Join on `__exit__`:** Signals a `threading.Event` stop flag, joins the polling thread for `join_timeout_s`, and if `thread.is_alive()` remains `True`, executes a bounded retry join of `min(retry_join_cap_s, max(0.05, 1.5 * join_timeout_s))` (`join_attempts == 2`).
- **Pre-`nvmlShutdown()` Liveness Barrier:** Invokes `backend.shutdown()` (`nvmlShutdown()`) **only when `not thread.is_alive()`**. If the polling thread is still alive after both join attempts, `nvmlShutdown()` is deferred (`shutdown_deferred_thread_alive = True`, `shutdown_ok = False`, `telemetry_complete = False`), and `validate_thread_safe_nvml_summary()` fails closed with `ERR_NVML_THREAD_ALIVE`.
- **Strict Post-`__exit__` Summary & Uncontrolled-Laptop Provenance:** Calling `summary()` prior to `__exit__` raises `ERR_NVML_PRE_EXIT_SUMMARY`. Valid summaries unconditionally carry `energy_power_status = "UNCONTROLLED_LAPTOP_NOT_CLAIMED"`, `ENERGY_DISCLAIMER`, full 64-bit `0x7FF` throttle-mask auditing, sampling-rate/duration/thermal bounds, and a canonical `summary_sha256`.

---

## 2. ISA Feature `-1` Sentinel & `u <= 128` `VPMADDUBSW` Overflow Telemetry Contract

### Eliminating False-Zero SIMD Parity Illusions (`ISA_METRIC_UNEXECUTED_SENTINEL = -1`)

When a kernel parity harness initializes SIMD max-error counters to `0`, running on a CPU that lacks AVX-512BW or AVX-512VNNI skips the SIMD branch and emits `0` error — masquerading as a verified pass. `silisense.nvml_thread_guard` enforces:

- `cpu_features` keys (`avx2`, `avx512f`, `avx512bw`, `avx512vl`, `avx512vnni`) must be strict non-bool integers in `{0, 1}` satisfying the x86-64 ISA hierarchy (`avx512bw/vl/vnni == 1 => avx512f == 1 => avx2 == 1`).
- Any metric bound to an unavailable ISA (`feature == 0`) **must equal `-1`** (`ISA_METRIC_UNEXECUTED_SENTINEL`). Emitting `0` fails closed with `ERR_ISA_UNEXECUTED_ZERO_SPOOF`.
- Any metric bound to an executed ISA (`feature == 1`) **must be `>= 0`** (never `-1`; leaking `-1` fails closed with `ERR_ISA_EXECUTED_SENTINEL_LEAK`).

### Exact `VPMADDUBSW` Signed-16-Bit Saturation Ceiling (`u <= 128`)

Non-VNNI x86 SIMD (`AVX2` / `AVX-512BW`) computes pairwise unsigned-by-signed byte dot products $u_{2i} s_{2i} + u_{2i+1} s_{2i+1}$ using `VPMADDUBSW` with signed 16-bit saturating horizontal addition into $[-32768, +32767]$ for $u \in [0, 255]$ and $s \in [-128, 127]$:

- **Exact safe ceiling (`u <= 128`):** $2 \cdot 128 \cdot (-128) = -32768 \ge -32768$ and $2 \cdot 128 \cdot 127 = +32512 \le +32767$ (`0` saturation drift across all signed weights).
- **First unsafe value (`u = 129`):** $2 \cdot 129 \cdot (-128) = -33024 < -32768$, which `VPMADDUBSW` silently clamps to `-32768` (**`+256` silent drift**), whereas `AVX-512VNNI` (`VPDPBUSD`) accumulates in 32-bit exact integer arithmetic with `0` drift.

`check_maddubs_u8_domain()` / `require_maddubs_u8_domain()` return `rc = 0` for `u <= 128` and fail closed with `rc = -2` (`ERR_U8_SAT_OVERFLOW`) on any lane `u >= 129`. `validate_u128_overflow_telemetry()` verifies the full cross-ISA (`scalar`, `avx2`, `avx512bw`, `avx512vnni`) boundary telemetry contract while enforcing `-1` sentinels for unexecuted ISAs.

---

## 3. Standalone CPU Verification (3-Mode Isolated Parity)

```bash
CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 make test-3mode

for flags in "-I -B" "-I -O -B" "-I -B -W error"; do
  CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 python3 $flags tests/run_all.py
  CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 python3 $flags silisense/nvml_thread_guard.py --self-test --json
done
```
