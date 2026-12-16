# UGS Phase 1 — Requirements and Compatibility Audit

Audit date: 2026-12-15
Repository: `D:\CAVDE-Experimental`
Reference repository: `D:\CAVDE` (READ-ONLY)
Branch: `experimental`

## 1. Scope and safety

This document records the current architecture, host environment, backend API availability, and proposed UGS contracts. It does not install packages, modify drivers, alter the Python file mapping, or touch model/checkpoint data.

- All future changes remain inside `D:\CAVDE-Experimental`.
- `D:\CAVDE` remains read-only.
- The tracked Python inventory is 52 files in each repository; all relative paths match exactly.
- No new Python files are authorized by this roadmap. Implementation must fit existing paired files unless the user explicitly approves a change to the 1:1 rule.
- Existing `checkpoints/vocab.json` modifications must be preserved.
- No commit, push, or remote change is authorized.

## 2. Current host and project runtime

| Item | Observed value |
|---|---|
| Operating system | Windows 11 Home Single Language, x64, build 10.0.26300 |
| GPU | Intel(R) UHD Graphics 770 |
| GPU PCI vendor/device | `VEN_8086`, `DEV_A780` |
| Display driver | 32.0.101.7092 |
| Project Python | 3.13.13, 64-bit |
| Project PyTorch | 2.12.1+cpu |
| CUDA | Not compiled into this PyTorch build; unavailable |
| ROCm/HIP | Not compiled into this PyTorch build; unavailable |
| PyTorch XPU | API probe returned unavailable |
| PyTorch MPS | Unavailable on this Windows host |
| torch-directml | Package not installed |
| PyTorch Vulkan/OpenCL backend attributes | Not exposed by this PyTorch build |
| Vulkan system utility | Present; Vulkan instance 1.4.313 |
| Vulkan physical device | Intel UHD Graphics 770 detected (integrated GPU) |
| Other runtime tools | `nvidia-smi`, `clinfo`, and `sycl-ls` not found |
| GPU runtime environment variables | `OLLAMA_VULKAN=1`; this does not imply PyTorch Vulkan support |

Important distinction: Vulkan can enumerate the Intel GPU on this host, but the current PyTorch build has no Vulkan execution backend. This is hardware/runtime discovery evidence only, not a usable CAVDE acceleration path.

## 3. Existing architecture audit

### Configuration — `cavde/config.py`

- `Config.device` is currently resolved at import time using `torch.cuda.is_available()`, otherwise `cpu`.
- The configuration has no automatic/manual selection policy, backend preference list, fallback switch, or structured device diagnostics.
- The current default is safe for this CPU-only PyTorch build, but it does not discover non-CUDA backends.

### Factory — `cavde/factory.py`

- `create_model()` creates the model without device placement.
- `create_dataloader()` enables pinned memory only when CUDA is available; this is CUDA-specific and should later use selected-backend capabilities.
- Precision casting accepts FP32/FP16/BF16 but does not validate device support before conversion.
- Dynamic INT8 currently requires CPU.
- No backend-specific code belongs in individual model layers.

### Training and validation — `cavde/engine.py`, `cavde/validator.py`

- `TrainingEngine` accepts a device string, moves the model and batches to that device, and creates a CUDA GradScaler only for CUDA FP16.
- Autocast uses the selected device type. Backend support must be probed before selecting non-CPU devices or precision modes.
- `ValidationEngine` independently accepts a device string and moves batches to it.
- Training and validation currently receive `CONFIG.device` separately; both must eventually consume one resolved device decision.

### Model and attention — `cavde/nn/brain.py`, `cavde/nn/attention.py`, `cavde/nn/layers.py`

- The model is composed of standard PyTorch tensor operations, linear layers, embeddings, normalization, and attention.
- SDPA is an optional optimized path with a manual attention fallback.
- A backend is not compatible merely because it can allocate a tensor. It must run the operations selected for the CAVDE workload, including the attention path and required dtype.

### Memory and entry points

- `cavde/memory.py` reports system/process RAM, not accelerator inventory or accelerator memory.
- `train.py`, `chat.py`, `evaluate.py`, and `benchmark.py` each participate in model loading or device placement. They currently do not share a single UGS resolution result.
- `chat.py` and `benchmark.py` currently rely on the model's default device; `evaluate.py` explicitly uses `CONFIG.device`; training passes it to the engine and validator.
- `export.py` copies checkpoint files and does not need device selection.

## 4. Backend compatibility matrix

The status below describes this host and the current project environment, not universal platform support.

| Backend | Current evidence | Phase 1 disposition |
|---|---|---|
| CPU | Always available; project PyTorch CPU build works | Mandatory baseline and fallback |
| NVIDIA CUDA | No NVIDIA GPU detected; current PyTorch is CPU-only | Not available on this host; retain as first accelerator target per roadmap |
| AMD ROCm | No AMD GPU/runtime; current PyTorch has no HIP build | Not available on this host; official PyTorch ROCm path is Linux-oriented |
| Intel XPU | Intel UHD 770 hardware detected, but `torch.xpu.is_available()` is false in this environment | Not executable here. Official Intel XPU validation matrix lists Arc/client and selected Core Ultra graphics, not this UHD 770; do not claim support without a real-device probe |
| Apple MPS | Windows host | Unsupported on this host; Apple platform adapter only |
| DirectML | No `torch-directml` package installed | Candidate Windows adapter; separate compatibility testing required. Microsoft describes the PyTorch DirectML path as public preview |
| Vulkan | Vulkan 1.4 runtime enumerates Intel UHD 770; no PyTorch Vulkan backend | Detection-only for this CAVDE/PyTorch path. A separate Vulkan inference runtime would be a distinct adapter, not a PyTorch device string |
| OpenCL | No `clinfo` utility or PyTorch OpenCL backend detected | Research-only; no supported execution adapter identified |

### External compatibility references

- PyTorch Intel XPU guide: https://docs.pytorch.org/docs/main/notes/get_start_xpu.html
- PyTorch additional platforms: https://docs.pytorch.org/get-started/additional-platforms/
- Microsoft DirectML with PyTorch: https://learn.microsoft.com/windows/ai/directml/pytorch-windows
- Microsoft DirectML PyTorch sample/repository: https://github.com/microsoft/DirectML/tree/master/PyTorch

Package/runtime compatibility must be rechecked at implementation time. Do not install or upgrade packages as part of this audit.

## 5. Proposed UGS vocabulary and data contract

### Backend/device status vocabulary

Use explicit states; never collapse hardware detection and executable support into one boolean.

- `unsupported`: the platform/device/backend combination is known not to be supported by the adapter.
- `not_detected`: no matching physical device or backend runtime was found.
- `detected_only`: hardware is visible, but no compatible execution runtime is available.
- `runtime_available`: the framework/runtime can enumerate and initialize the backend, but CAVDE operation probes have not all passed.
- `probe_passed`: required allocation, synchronization, and representative CAVDE operation probes passed.
- `partial`: basic execution works, but one or more optional capabilities (for example a dtype or SDPA) are unavailable.
- `failed`: a runtime or operation probe failed; include a diagnostic and do not auto-select.
- `not_tested`: the capability was not tested or could not be queried.

Selection is a separate result from capability status. A device may be `probe_passed` but not selected because another compatible device ranks higher.

### Device record (conceptual schema)

Each CPU or accelerator record should expose:

- `id`: stable process-local identifier.
- `kind`: `cpu` or `accelerator`.
- `name`, `vendor`, `device_index`.
- `backend`: execution adapter identifier, such as `cpu`, `cuda`, `xpu`, `mps`, `directml`, or a separately defined `vulkan_runtime`.
- `hardware_status` and `runtime_status`.
- `execution_status`: one of the status values above.
- `supported_dtypes`: only dtypes verified by probes.
- `supported_operations`: allocation, synchronization, matrix multiplication, and attention/SDPA results.
- `memory_total_bytes` and `memory_available_bytes`: nullable when unavailable.
- `diagnostics`: human-readable reasons, warnings, and probe failures.

Unavailable metrics must be `null`/unavailable, never reported as zero.

### Probe contract

Before a backend can be auto-selected, Phase 3 must verify, with small bounded tensors:

1. Device allocation and transfer.
2. Synchronization and error propagation.
3. Matrix multiplication.
4. The CAVDE attention path, including SDPA when advertised as supported.
5. Each precision mode independently (FP32, FP16, BF16).
6. Memory query behavior where the runtime exposes a reliable API.

Probe failures must release temporary tensors, preserve CPU usability, and record the failure. A successful generic tensor operation alone is not sufficient to claim full CAVDE support.

## 6. Device selection policy requirements

- CPU is always included as the mandatory fallback.
- Automatic selection considers only devices whose required operation probes passed.
- Device ranking uses verified capability and available memory; vendor names alone are not ranking criteria.
- Manual selection is strict: if the requested device/backend is unavailable or fails probing, return a clear error rather than silently selecting another accelerator.
- CPU fallback is explicit and configurable for automatic selection.
- Diagnostics explain detected devices, rejected candidates, selected device, and fallback reason.
- A direct Vulkan runtime, if ever implemented, must remain a separate adapter with its own model/runtime integration and tests; it must not be labelled as PyTorch CUDA/XPU/MPS.

## 7. File-mapping implementation constraint

The tracked Python inventory was rechecked using Git:

- Original tracked Python files: 52.
- Experimental tracked Python files: 52.
- Missing relative paths: none.
- Extra relative paths: none.

No new `.py` files are permitted under the current agreement. The first implementation must be designed within existing paired files (for example configuration, factory, memory/diagnostics, and engine integration) or request explicit approval before changing the file-pairing rule.

## 8. Phase 1 conclusion

Phase 1 requirements and compatibility audit are complete.

- Existing configuration, factory, engine, memory, model, attention, and entry-point paths were audited.
- Current OS, GPU, PyTorch build, and available backend APIs were recorded without installing packages or changing drivers.
- The hardware/runtime/execution distinction and status vocabulary are defined.
- The common device record and probe contract are defined.
- The Python 1:1 constraint and Original read-only boundary are preserved.

Phase 2 may begin next: implement CPU and GPU hardware/backend discovery, keeping detection-only devices distinct from executable devices. No accelerator has been claimed as usable based on this audit alone.


---

## 9. Phase 2 implementation and verification

Implementation is contained in the existing paired file `cavde/memory.py`; no new Python module was added. Discovery tests are in the existing paired file `tests/test_validator.py`.

### Implemented

- `DeviceInfo` records each CPU or accelerator/backend candidate with separate hardware, runtime, and execution status fields.
- `DeviceDiscovery.discover()` always returns a CPU baseline and represents each discovered physical GPU independently for CUDA, ROCm, Intel XPU, Apple MPS, DirectML, and Vulkan.
- Windows hardware inventory reads display-adapter registry entries and PCI vendor IDs. Linux inventory reads DRM/sysfs. macOS inventory uses `system_profiler`.
- Framework discovery checks PyTorch CUDA/ROCm, XPU, MPS, and the optional `torch_directml` package without making those packages mandatory.
- Vulkan inventory uses `vulkaninfo` when available. Vulkan enumeration is detection-only; it is not represented as a PyTorch execution adapter.
- Backend applicability is evaluated by vendor and operating system. Unsupported combinations are labelled `unsupported`; missing runtimes are `not_detected`; runtime enumeration is `runtime_available` but remains `not_tested` for execution until Phase 3.
- Hardware and framework enumeration errors are retained in diagnostics, including on the CPU record when no accelerator can be listed.
- CPU total/available RAM is reported where available. Accelerator memory is nullable when no reliable API supplies it. Integrated Intel graphics shared memory is not misreported as dedicated VRAM.
- Framework-only devices are retained when the OS inventory cannot safely match their names. Multiple devices are not guessed into one another.

### Verification on the current Windows host

- CPU: Intel 13th Gen host CPU; hardware detected and CPU runtime available.
- GPU: Intel UHD Graphics 770; hardware detected.
- CUDA and ROCm: unsupported for this Intel GPU.
- Intel XPU: runtime not detected; execution remains detection-only.
- MPS: unsupported on Windows.
- DirectML: optional runtime not detected.
- Vulkan: Vulkan loader enumerates the Intel GPU, but this project has no PyTorch Vulkan execution adapter; detection-only.
- No accelerator is marked executable or selectable before Phase 3 operation probes.

### Tests and invariants

- Full unit suite: 32/32 passed after the final Phase 2 changes.
- Python syntax compilation: passed for the changed discovery and test modules.
- Python AST audit: all 52 tracked Experimental Python files parsed successfully.
- Python path parity: 52 Original and 52 Experimental tracked Python paths; no missing or extra paths.
- `git diff --check`: passed; only existing LF/CRLF conversion warnings were emitted.
- Original repository status remains the pre-existing `M checkpoints/vocab.json` only. No Original files were changed by this work.
- Experimental `checkpoints/vocab.json` remains preserved; no checkpoint or vocabulary artifact was intentionally rewritten by discovery tests.
- No commit, push, or remote change was performed.

### Phase 2 conclusion

The Phase 2 acceptance criteria are met for the current host and the tested discovery paths. This does not validate accelerator execution. Phase 3 must still run bounded allocation, synchronization, matrix multiplication, attention/SDPA, precision, and memory-query probes on any runtime that is actually available. Real-device accelerator support remains unclaimed until those probes pass.


---

## 10. Phase 3 implementation and verification

Capability probing is implemented in the existing paired file `cavde/memory.py` through `CapabilityReport` and `DeviceCapabilityProbe`. No new Python module was added.

### Probe behavior

- Devices without an executable framework runtime are reported as `unusable`; operation states are `not_tested`, not falsely reported as failed or passed.
- Runtime-backed devices are tested with small bounded tensors for allocation/transfer, synchronization, FP32 matrix multiplication, the manual causal-attention path, and SDPA when exposed by the installed PyTorch build.
- FP32, FP16, and BF16 are tested independently. Only passing dtypes are listed as supported.
- Memory-query availability is reported separately. Missing or unreliable memory APIs remain unavailable rather than being represented as zero.
- Required-operation failure produces a failed capability report. Optional precision or SDPA gaps produce a partial report when the required baseline operations pass.
- Temporary tensors are scoped to the probe and released on exit. Exceptions are captured in diagnostics so a failed accelerator probe does not terminate CPU operation.

### Current-host results

- CPU: `probe_passed`; FP32, FP16, and BF16 passed; allocation/transfer, synchronization, matrix multiplication, manual attention, and SDPA passed; system memory query available.
- Intel UHD 770 / CUDA / ROCm / XPU / MPS / DirectML / Vulkan candidates: `unusable` because no compatible executable PyTorch runtime is available on this host. Their operations are correctly reported as `not_tested`.
- No GPU execution success is claimed. Real-device accelerator probing remains necessary on hosts with the relevant runtime and hardware.

### Tests and invariants

- Full unit suite: 36/36 passed.
- CPU capability probe passed all required operations and all three precision modes.
- Detection-only GPU candidates were not probed and were not marked usable.
- A simulated accelerator allocation failure produced a failed report while subsequent CPU tensor operations remained functional.
- Python syntax compilation passed for the changed modules.

### Phase 3 conclusion

The capability-probe implementation and CPU baseline are verified in the current environment. Accelerator-specific operation support remains unverified because this host has no executable accelerator runtime. This limitation must remain visible in reports and release documentation.


---

## 11. Phase 4 implementation and verification

Automatic/manual selection is implemented in the existing paired file `cavde/memory.py` through `DeviceSelection` and `DeviceSelector`.

### Selection behavior

- Automatic selection considers only devices with a capability report whose required operations and requested precision passed.
- SDPA can be required or relaxed explicitly. Precision requirements are configurable per selection call.
- Eligible accelerators rank ahead of CPU. Accelerator ranking uses probe completeness, verified dtype coverage, available memory, total memory, and a stable device identifier; vendor names are not ranking inputs.
- CPU fallback is configurable. If no accelerator qualifies and fallback is enabled, a probed CPU may be selected.
- Manual selection accepts an exact device ID or an unambiguous backend name. Missing, ambiguous, or failed requests return a diagnostic with no silent fallback.
- The result reports the selected device, selection mode, fallback use, and rejection/selection diagnostics.

### Verification

- Targeted selector/discovery/probe tests: 19/19 passed.
- Tests cover accelerator preference, CPU fallback, disabled fallback, required precision, manual strictness, and ambiguous backend requests.
- Full unit suite after the final Phase 4 test additions: 42/42 passed.
- The current host has no executable accelerator runtime, so its live automatic selection resolves to the verified CPU baseline. Mocked inventory tests exercise accelerator ranking without claiming real GPU support.

### Phase 4 conclusion

The deterministic selector and its policy tests are implemented. Phase 5 must integrate this interface into configuration, model construction, checkpoint loading, training, validation, inference, and entry points. No entry point has been switched to the selector yet.


---

## 12. Phase 5 implementation and verification

The UGS resolver is exposed by `cavde.factory.resolve_device()` and returns the selected PyTorch device, matching `DeviceInfo`, capability report, and selection diagnostics. Configuration now defaults to `device = "auto"` and exposes `allow_cpu_fallback`.

### Integrated entry points and runtime paths

- Training resolves one device before initialization and passes it to `TrainingEngine` and `ValidationEngine`.
- Chat, evaluation, and benchmark use the same resolver and move loaded/constructed models through `place_model()`.
- Checkpoints continue to load through the existing CPU mmap/meta path; model tensors are moved to the resolved device after loading/assignment.
- `GreedyGenerator` places token tensors on the model's actual device.
- Training and inference precision requests are checked against the selected device's tested dtype report. Unsupported requests fall back to verified FP32 with a diagnostic.
- Dynamic INT8 inference quantization remains CPU-only. Automatic selection explicitly chooses CPU for INT8; a manual non-CPU request fails clearly rather than trying to move a CPU-only quantized model.
- Dataset streaming and DataLoader behavior remain independent of device selection.

### Failure handling

- Model-placement failures include the selected device context.
- Training runtime failures clear pending gradients, reset accumulation state, attempt supported cache cleanup, and raise a device-specific error instead of continuing with stale gradients.
- Validation reports device-specific failures and restores the model's previous train/eval mode.
- Inference forward failures include the actual model device in the error.

### Verification

- Full unit suite after integration and failure-handling changes: 49/49 passed.
- All changed runtime and entry-point modules passed `py_compile`.
- `train`, `chat`, `evaluate`, and `benchmark` imported successfully.
- Live automatic resolution selected the probed CPU baseline; CPU FP32/BF16 precision resolution succeeded.
- `main.py --help` passed.
- Existing checkpoint mmap/meta tests continue to pass. Actual accelerator checkpoint transfer remains unverified because no accelerator runtime is available on this host.
- Training itself was not started, so the existing `checkpoints/vocab.json` and checkpoint artifacts were not intentionally rewritten.

### Phase 5 conclusion

All current-host integration paths use the common resolver and preserve the CPU baseline. Real accelerator execution, checkpoint transfer, and backend-specific training remain unverified until tested on compatible hardware. No accelerator support claim is made from CPU-only results.


---

## 13. Phase 6 implementation and verification

Per-device telemetry is implemented in `cavde/memory.py` through `DeviceMetrics` and `DeviceMonitor`.

### Monitoring behavior

- CPU reports system RAM total/available and process RSS; CPU utilization and temperature remain unavailable.
- CUDA/ROCm report framework memory total/free/allocated/reserved where the runtime exposes those APIs.
- Intel XPU reports memory metrics only when its PyTorch runtime exposes the corresponding query functions.
- Apple MPS reports allocated/driver memory only when the runtime exposes those functions; total/free memory remain unavailable unless a reliable API exists.
- NVIDIA utilization and temperature are queried only through optional NVML (`pynvml`). No telemetry package or driver was installed.
- Unsupported metrics remain `None` and render as `unavailable`, never as zero.

### Multi-device benchmark behavior

- The benchmark discovers and probes the inventory, then benchmarks every eligible device independently when `device = "auto"`; an explicit device setting restricts the run to that device.
- Each candidate receives a copy of the same base model weights and the same deterministic prompt/token workload.
- Runs include one warm-up and three measured generations, explicit synchronization around timing, average latency, generated-token throughput, model storage, per-device memory, process/system memory, and available telemetry.
- Output identifies the actual device/backend, precision, quantization, model configuration, checkpoint source, PyTorch/Python/OS versions, and warm-up/measured run counts.
- A failure on one candidate is reported and does not prevent later candidates from being attempted or change normal inference behavior.

### Current-host benchmark evidence

- Only the CPU passed capability checks; no accelerator benchmark was possible on this CPU-only PyTorch installation.
- Benchmark completed: 1/1 eligible device runs.
- Device: host CPU, backend `cpu`.
- Model: 16,418,543 parameters; 62.63 MiB parameter storage.
- Model source: random untrained initialization because no `last.pt` checkpoint exists. The benchmark therefore measures execution speed, not model quality.
- Workload: prompt `halo`, 32 generated-token limit, top-k 1; one warm-up and three measured runs.
- Average generation latency: 232.74 ms; throughput: 137.49 tokens/s.
- At benchmark completion, system RAM available was approximately 340.82 MiB. A later lightweight snapshot reported approximately 673.2 MiB available. Avoid interpreting these host-wide values as dedicated GPU memory.

### Tests and invariants

- Full unit suite: 55/55 passed.
- Tests cover CPU metrics, unavailable telemetry, mocked accelerator memory APIs, candidate enumeration, INT8 CPU-only restrictions, and strict manual benchmark selection.
- Benchmark execution completed without modifying checkpoint or vocabulary contents.
- No accelerator performance result is claimed.

### Phase 6 conclusion

Monitoring and benchmark infrastructure is implemented and exercised on the CPU baseline. Real accelerator memory/telemetry and comparative GPU benchmark results remain pending compatible hardware and runtime access.


---

## 14. Phase 7 partial work — multi-device planning

A conservative `MultiDevicePlanner` and `MultiDevicePlan` have been added to the existing paired `cavde/memory.py`. This is planning/validation only; it does not launch workers or wrap models for multi-GPU execution.

- Multi-device inventory is already supported by discovery and covered by the multiple-device tests.
- The planner is opt-in (`enabled=False` by default) and considers only devices whose required capability probes passed.
- Mixed-backend and mixed-vendor candidates are rejected.
- A homogeneous CUDA/ROCm group receives a candidate `torch.distributed.DistributedDataParallel` strategy, explicitly marked as unimplemented and unvalidated.
- Other backends are reported as unsupported until a validated multi-device strategy exists.
- The planner records the minimum known free-memory value so later workload planning can respect the smallest device. Unknown memory remains unknown.
- Tests cover disabled mode, fewer than two devices, homogeneous CUDA planning, mixed-vendor rejection, and unsupported XPU strategy.

Current host limitation: only one physical Intel UHD 770 GPU is detected, and it has no executable PyTorch accelerator runtime. There are no two compatible accelerator devices available for real multi-GPU testing.

Phase 7 therefore remains incomplete. No multi-GPU execution, distributed process launch, memory sharding, or scaling benchmark has been added. Single-device and CPU execution paths remain unchanged.


---

## 15. Phase 8 partial work — documentation and current-host validation

### Completed in this session

- Automated discovery, capability, selection, fallback, telemetry, benchmark-candidate, and failure-handling tests are present in the existing paired test modules.
- Full Windows CPU-baseline test suite: 60/60 passed.
- All project modules and tests passed `compileall`.
- The train, chat, evaluate, and benchmark entry points imported successfully; automatic resolution selected the verified CPU device.
- `main.py --help` passed.
- Backend prerequisites and verified status are documented in `docs/installation.md`.
- Benchmark methodology and the measured CPU-only baseline are documented in `docs/benchmark.md`.
- Project status and entry points are summarized in `README.md`.

### Remaining Phase 8 validation

- Linux CPU-only validation was not performed in this session.
- No real CUDA, ROCm, XPU, MPS, or DirectML accelerator was available for hardware validation.
- No hardware-specific CI integration tests were run.
- macOS/MPS discovery and execution remain unverified on real Apple hardware.
- Cross-platform release readiness is therefore not established.

### Final repository invariants

- Original and Experimental each contain 52 tracked Python files with exact matching relative paths.
- All 52 Experimental Python files pass AST parsing.
- Full unit suite: 60/60 passed.
- `git diff --check` passed; Git emitted only LF-to-CRLF conversion warnings.
- The Original repository still reports only its pre-existing `M checkpoints/vocab.json` change; this session did not modify Original.
- Experimental `checkpoints/vocab.json` remains the pre-existing modified user artifact and was not intentionally rewritten.
- The legacy `tasks/ROADMAP.md` is unchanged.
- The active `docs/roadmap.md` was changed only by checklist updates after verified work.
- Current branch remains `experimental`; no commit, push, publish, or remote change was performed.

Phase 8 remains incomplete until Linux and real accelerator validation evidence exists. The UGS implementation must continue to describe unvalidated backends as unsupported, unavailable, or detection-only.
