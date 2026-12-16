# CAVDE Experimental Roadmap

> This is the active roadmap for new work in `D:\CAVDE-Experimental`.
> The legacy roadmap at `tasks/ROADMAP.md` is preserved and must not be edited.
> The Original repository at `D:\CAVDE` is READ-ONLY.

## Project Rules

- [ ] Keep all implementation changes inside `D:\CAVDE-Experimental`.
- [ ] Never modify, rename, move, or delete files in `D:\CAVDE`.
- [ ] Preserve the existing one-to-one Python file mapping: every Experimental `.py` must have its matching Original relative path. Do not add or remove Python files unless the user explicitly approves changing this rule.
- [ ] Preserve existing user data, especially `checkpoints/vocab.json`; do not overwrite it during tests.
- [ ] Do not edit `tasks/ROADMAP.md`.
- [ ] Do not commit, push, publish, or change remotes without explicit permission.
- [ ] Update this roadmap's checkboxes only when the corresponding work is actually completed and verified.
- [ ] Do not change the scope, phase order, or acceptance criteria without the user's approval.

## Current Experimental Foundation

The following capabilities have already been implemented. They are the baseline for the next phases, not a proposal to reimplement them.

- [x] Memory-mapped checkpoint loading with a regular-loading fallback.
- [x] Meta-device model initialization and assigned checkpoint weights for inference.
- [x] Lazy TXT/JSONL dataset access using byte-offset indexing.
- [x] Configurable DataLoader workers, prefetching, and pin-memory behavior.
- [x] PyTorch SDPA with manual attention fallback.
- [x] Causal attention and padding-mask propagation.
- [x] Activation checkpointing.
- [x] Gradient accumulation, including partial accumulation-window handling.
- [x] Optional FP16/BF16 training and inference precision.
- [x] AdamW and Adafactor optimizer choices.
- [x] Optional dynamic INT8 quantization and an experimental TorchAO INT4 adapter.
- [x] RAM/process-memory reporting.
- [x] Updated chat, benchmark, evaluate, export, and training entry points.
- [x] Unit test suite: 25/25 tests passed in the recorded CPU environment.
- [x] Python path parity audit: 52 Original paths matched by 52 Experimental paths at the last audit.

### Known validation limits

- CUDA and other accelerator backends have not been validated in the current project virtual environment.
- The recorded benchmark uses random, untrained weights and does not measure model quality.
- Full training has not been run because the existing vocabulary/checkpoint artifacts must be protected.
- INT4 has not been tested because TorchAO was unavailable.
- CPU-only benchmark results must not be presented as GPU performance results.

---

# Next Major Feature: Universal GPU System (UGS)

## Goal

Build a hardware-aware device system that discovers available compute devices, checks which acceleration backends can actually execute CAVDE operations, selects a compatible device, and provides a safe CPU fallback.

UGS must distinguish between:
1. A physical GPU being present.
2. A driver/runtime being installed and usable.
3. A framework backend being available.
4. The operations and precision required by CAVDE being supported.

A GPU must not be marked usable merely because hardware or a vendor utility can detect it.

## UGS Design Requirements

- [ ] Hardware discovery: identify available GPU devices and their vendors/models where the operating system exposes this information.
- [ ] Backend discovery: independently detect framework/runtime support for CUDA, ROCm, Intel XPU, Apple MPS, DirectML, and Vulkan where applicable.
- [ ] Capability reporting: report supported dtypes, relevant attention operations, device memory information, and known limitations when queryable.
- [ ] Device inventory: represent CPU and every discovered accelerator as structured device records.
- [ ] Compatibility validation: perform a small safe runtime probe before declaring a backend usable.
- [ ] Automatic selection: select only among devices that pass compatibility checks.
- [ ] Manual selection: allow users to request a device/backend explicitly and return a clear error if it is unavailable.
- [ ] CPU fallback: fall back safely when automatic selection finds no usable accelerator.
- [ ] Diagnostics: explain why a device/backend was accepted, rejected, or skipped.
- [ ] Monitoring: expose device memory and utilization when supported; unsupported metrics must be reported as unavailable, not fabricated.
- [ ] Configuration: provide predictable settings for automatic selection, explicit device selection, and fallback behavior.
- [ ] Integration: route model placement and supported runtime operations through the selected device without scattering vendor-specific checks across the codebase.

## Backend Support Strategy

Implement and validate backends incrementally. Availability depends on operating system, hardware, driver, PyTorch build, and package versions.

- [ ] CPU — mandatory baseline and fallback.
- [ ] NVIDIA CUDA — first accelerator target.
- [ ] AMD ROCm — add where the supported platform and PyTorch build are available.
- [ ] Intel XPU — add where the supported Intel runtime and PyTorch build are available.
- [ ] Apple MPS — add and validate on supported Apple hardware.
- [ ] Microsoft DirectML — investigate as an optional Windows adapter; do not assume full PyTorch operator coverage.
- [ ] Vulkan — investigate as an optional/experimental runtime; Vulkan device discovery alone does not provide a complete PyTorch backend.
- [ ] OpenCL — research only until a maintained, compatible execution path is identified.

A backend is considered supported only after its adapter, runtime probe, representative CAVDE operations, and tests pass on a real compatible device. Detection-only support must be labelled as detection-only.

## Implementation Phases

### Phase 1 — Requirements and Compatibility Audit

- [x] Audit the current `config.py`, `factory.py`, `engine.py`, `memory.py`, model placement, and benchmark paths.
- [x] Record the supported operating systems and available backend APIs without installing packages or changing the environment unnecessarily.
- [x] Define a common device/capability record and backend status vocabulary.
- [x] Define how UGS will fit the existing one-to-one Python file mapping. Do not add new `.py` files without explicit approval.
- [x] Document backend-specific limitations and minimum runtime requirements.

**Acceptance criteria**
- The design distinguishes hardware discovery from executable backend availability.
- The design preserves the Original repository read-only and the Python 1:1 mapping.
- No existing user data or checkpoint artifacts are modified.

### Phase 2 — Device and Backend Discovery

- [x] Implement CPU discovery.
- [x] Implement GPU hardware discovery using available OS/framework interfaces.
- [x] Detect backend availability independently for each discovered device.
- [x] Capture device name, vendor, backend, device index, and available memory where supported.
- [x] Return structured diagnostics for missing drivers, unavailable runtimes, and unsupported platforms.

**Acceptance criteria**
- CPU is always represented.
- Multiple detected GPUs can be listed independently.
- A detected physical GPU is not automatically marked executable.
- Discovery works when optional vendor packages are absent.

### Phase 3 — Capability Probing

- [x] Probe device allocation and synchronization safely.
- [x] Probe supported precision modes without assuming FP16/BF16 support.
- [x] Probe the operations required by CAVDE, including matrix operations and attention/SDPA where applicable.
- [x] Record memory-query availability and capability limitations.
- [x] Ensure failed probes release allocated resources and do not crash CPU operation.

**Acceptance criteria**
- Each backend has an explicit usable/unusable/partially-supported result.
- Unsupported operations are reported clearly.
- Probe failures do not leave the model or process in a corrupted device state.

### Phase 4 — Automatic and Manual Device Selection

- [x] Implement deterministic automatic selection from compatible devices.
- [x] Use capability and available-memory information; do not rank devices by vendor name alone.
- [x] Support explicit device/backend selection.
- [x] Implement configurable CPU fallback.
- [x] Explain the selection decision in logs and diagnostics.

**Acceptance criteria**
- Automatic selection never chooses a backend that failed its runtime probe.
- Manual selection never silently switches to another accelerator.
- CPU fallback works when no accelerator is usable.
- Selection can be tested with mocked device inventories.

### Phase 5 — CAVDE Runtime Integration

- [x] Integrate selected device placement with model construction and checkpoint loading.
- [x] Integrate the selected device with training and validation engines.
- [x] Integrate inference, chat, evaluation, and benchmark entry points.
- [x] Make precision selection depend on actual tested device capabilities.
- [x] Ensure checkpoint mmap/meta loading remains correct with CPU-to-device transfer.
- [x] Keep dataset SSD streaming independent from accelerator selection.
- [x] Handle out-of-memory and device-loss errors with clear diagnostics and safe failure behavior.

**Acceptance criteria**
- All entry points use one consistent device-selection path.
- CPU behavior remains correct.
- Existing checkpoint formats remain compatible.
- Device-specific behavior is isolated behind the UGS interface.

### Phase 6 — Monitoring and Benchmarking

- [x] Add per-device memory reporting where supported.
- [x] Add utilization/temperature reporting only where reliable APIs expose it.
- [x] Benchmark CPU and each available accelerator separately.
- [x] Report backend, device, precision, model configuration, software versions, warm-up, latency, throughput, and memory.
- [x] Compare results using the same model weights and workload.
- [x] Clearly distinguish unavailable metrics from zero-valued metrics.

**Acceptance criteria**
- Benchmark output identifies the actual device and backend used.
- CPU and accelerator results are not mixed or mislabelled.
- Benchmark failures do not invalidate normal inference.

### Phase 7 — Multi-GPU Support

- [x] Inventory multiple compatible devices.
- [x] Evaluate PyTorch-supported data/model parallel approaches.
- [ ] Add multi-GPU execution only after single-device behavior is stable.
- [ ] Handle devices with different memory sizes and capabilities.
- [ ] Benchmark multi-GPU execution against the best single-device baseline.

**Acceptance criteria**
- Multi-GPU mode is opt-in until validated.
- Unsupported mixed-vendor combinations are rejected clearly.
- Single-GPU and CPU paths remain available.

### Phase 8 — Cross-Platform Validation and Release

- [ ] Validate CPU-only operation on Windows and Linux.
- [ ] Validate each accelerator backend on real supported hardware.
- [x] Add automated tests for discovery, selection, fallback, and error handling.
- [ ] Add hardware-specific integration tests where CI hardware is available.
- [x] Document installation requirements per backend.
- [x] Update benchmark and user documentation with verified support status.

**Acceptance criteria**
- The test suite passes on the CPU baseline.
- Each claimed accelerator backend has real-device validation evidence.
- Unsupported backends are clearly marked unsupported or experimental.
- No changes are made to the Original repository.

---

## Definition of Done

UGS is complete only when device discovery, capability probing, automatic/manual selection, CPU fallback, runtime integration, diagnostics, and tests work together. Listing a GPU or detecting a vendor runtime alone is not completion.

## Deferred Work

The following items are not part of the initial UGS implementation unless separately approved:

- Distributed training across multiple computers.
- Remote GPU execution.
- Automatic driver installation or driver modification.
- Installing large vendor runtimes automatically.
- Promising universal support for every GPU through one backend.
