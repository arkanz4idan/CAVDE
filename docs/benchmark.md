# Benchmark

Run:

```bash
uv run python main.py benchmark
```

The UGS benchmark:

- Discovers devices and runs capability checks before selecting benchmark candidates.
- In automatic mode, benchmarks every device that passes the same required capability checks. An explicit `CONFIG.device` restricts the run to that device.
- Copies the same base model weights to each candidate device.
- Uses the same prompt (`halo`), a 32-token generation limit, and top-k 1 for deterministic token selection.
- Runs one warm-up generation and three measured generations per device.
- Synchronizes accelerator work around timing where the backend exposes a synchronization API.
- Reports device/backend, precision, quantization, model configuration, software versions, model storage, average latency, generated tokens, throughput, device memory, system memory, and available telemetry.
- Reports unsupported metrics as `unavailable`; it does not invent zero values.
- Continues to other devices if one candidate fails.

## Interpreting results

A benchmark with no trained checkpoint uses random, untrained model weights. It measures runtime throughput only; it does not measure model quality.

INT8 dynamic quantization is CPU-only. Automatic INT8 benchmarking therefore runs on CPU. A manual non-CPU request is rejected instead of silently switching devices.

Device telemetry is best-effort:
- CUDA/ROCm/XPU/MPS memory values are shown only when the framework exposes a reliable query.
- NVIDIA utilization and temperature require optional NVML support.
- CPU utilization and temperature are not currently reported.
- Missing values are displayed as `unavailable`.

## Recorded baseline

Environment: Windows 11 x64, Python 3.13.13, PyTorch 2.12.1+cpu, Intel UHD 770 detected but not executable by the current PyTorch build.

The recorded CPU run used 16,418,543 parameters and 62.63 MiB of model storage, with no trained checkpoint present:

| Metric | Result |
|---|---:|
| Average generation latency | 232.74 ms |
| Throughput | 137.49 tokens/s |
| Warm-up | 1 run |
| Measured generations | 3 |
| Eligible devices | 1 CPU |

This is a CPU-only result from random weights. It must not be presented as GPU performance or as a measure of CAVDE answer quality. Host RAM availability was low during the run, so the measurement is environment-dependent.

See [UGS Compatibility Audit](UGS_COMPATIBILITY_AUDIT.md) for full evidence and limitations.
