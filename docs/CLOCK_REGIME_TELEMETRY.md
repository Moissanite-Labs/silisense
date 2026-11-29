# Read-Only NVML Clock-Regime Telemetry & Microsecond Jitter Meter (`silisense.clock_regime_telemetry`)

`silisense.clock_regime_telemetry` provides strictly read-only GPU clock/P-state/throttle regime classification, Xid-79 `pci.bus_id` identity-pinned fallback, a simulated `BAR0` `NO_READ` multicast firewall, and a `<= 50 us` monotonic `hi-lo-hi` jitter filter (`HiLoHiJitterMeter`) for pre-benchmark stability gating and extended NVML reporting.

## Safety & Read-Only Contract

- **Zero Clock or Power Mutations:** Never invokes `nvmlDeviceSetGpuLockedClocks`, `nvidia-smi -lgc`, `-rgc`, `-lmc`, `-ac`, `-pm`, `-pl`, `-c`, or `-r`. All `nvidia-smi` subprocess invocations are gated by `validate_readonly_nvidia_smi_argv()` (trusted executable allowlist, validated `-i`/`--id` target, allowlisted `--query-gpu=` / `--query-compute-apps=` fields, and CSV format checks).
- **Zero CUDA Contexts / Zero PyTorch Imports:** Pure Python 3 stdlib (`ctypes` read-only bindings to `libnvidia-ml.so.1` only when probing live NVML).
- **Uncontrolled Laptop Policy:** Extended energy+clock summaries (`summarize_nvml_clock_samples`) preserve all 5 `REQUIRED_NVML_ENERGY_FIELDS` and unconditionally embed `energy_power_status = "UNCONTROLLED_LAPTOP_NOT_CLAIMED"` and `ENERGY_DISCLAIMER`.

## Physical & Timing Scope Boundaries

1. **Macroscopic NVML (`4.74-9.84 ms` ioctl / `~100 ms` ZOH) vs Microsecond Jitter (`<= 50 us`):**
   Live `ctypes` multi-attribute NVML probe bundles take ~`4.74-9.84 ms` per read cycle on host hardware, and NVML board-power updates operate on a `~100 ms` zero-order hold (`ZOH`) ceiling. Consequently:
   - `probe_gpu_clock_stability(settle_s=0.3)` certifies macroscopic clock/P-state/throttle regimes before and after a `0.3s` settle window (`DEFAULT_SETTLE_S = 0.3`, capped at `MAX_SETTLE_S = 10.0`).
   - `HiLoHiJitterMeter` (`DEFAULT_MAX_READ_SPAN_NS = 50_000`) filters OS preemption spikes on high-rate monotonic counter or register reads (including 36-bit split `hi-lo-hi` rollover retries and wrap-safe deltas) without claiming sub-millisecond power transients from NVML.
2. **Fail-Closed Regime Precedence (`classify_benchmark_clock_regime`):**
   - `THERMAL_THROTTLED`: `HW_SLOWDOWN`, `SW_THERMAL_SLOWDOWN`, `HW_THERMAL_SLOWDOWN`, or `temp_c >= thermal_ceiling_c` (`85 C`).
   - `EXTERNAL_CLOCK_CLAMP`: `P0` + `APPLICATIONS_CLOCKS_SETTING` (`0x2`) below max clock OR silent `P0` clamp (`sm_clock_mhz / max_sm_clock_mhz < 1/2` or `graphics_clock_mhz / max_graphics_clock_mhz < 1/2`, including heterogeneous or split-domain sequences).
   - `POWER_CAPPED`: `SW_POWER_CAP` (`0x4`) or `HW_POWER_BRAKE_SLOWDOWN` (`0x80`).
   - `THROTTLED_OR_UNKNOWN_REASON`: Any nonzero throttle bit outside `GPU_IDLE` (`0x1`), including `SYNC_BOOST` (`0x10`), `DISPLAY_CLOCK_SETTING` (`0x100`), `BOARD_LIMIT` (`0x200`), `RELIABILITY` (`0x400`), and upper 64-bit unknown bits (`1 << 63`).
   - `TELEMETRY_INCOMPLETE` (`INDETERMINATE`): Any missing/non-positive domain clock (`max_sm_clock_mhz <= 0`, `max_graphics_clock_mhz <= 0`), missing `pstate < 0`, failed/absent NVML getter, or `< 2` samples.
   - `DYNAMIC_BOOST_COLLAPSE`: Non-throttled clock drop `>= 1/4` from earlier peak across a multi-sample run.
   - `MIXED_IDLE_ACTIVE` (`UNSTABLE_IDLE_TRANSITION`): Mixed `GPU_IDLE` (`0x1`) and active sample windows.
   - `IDLE_STATE`: All samples clean `GPU_IDLE` (`0x1`).
   - `PSTATE_CAPPED`: Active sample stuck in `P > 0` without `GPU_IDLE`.
   - `NOMINAL_UNCLAMPED`: Multi-sample `P0` unthrottled boost with complete telemetry.

## Resource Guard & CLI Integration

- **Standalone Selftest (`silisense-clock`):**
  ```bash
  python3 -I -B silisense/clock_regime_telemetry.py --self-test --json
  ```
- **Resource Guard Clock Stability Gate (`silisense-guard`):**
  Pass `--require-gpu-idle --require-gpu-clock-stable` (with optional `--gpu-index`, `--gpu-uuid`, `--settle-seconds`) to enforce the `0.3s` pre-launch stability gate (`CLOCK_REGIME_UNSTABLE` on clamp, thermal/power/unknown throttle, boost collapse, mixed idle/active, incomplete telemetry, or identity drift).
