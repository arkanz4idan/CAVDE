# CAVDE Experimental

CAVDE Experimental is the isolated development workspace for experiments on the CAVDE AI framework. The Original repository is kept read-only; experimental implementation changes belong in this repository.

## Current focus: Universal GPU System (UGS)

UGS discovers compute devices, probes actual PyTorch operation support, selects a compatible device, and provides a CPU fallback. Hardware visibility alone never counts as executable support.

### Verified status

- CPU: validated baseline.
- Intel UHD Graphics 770: detected by the host OS and Vulkan inventory, but not executable through the current PyTorch CPU-only build.
- CUDA, ROCm, XPU, MPS, DirectML: no compatible executable runtime validated on the current host.
- Vulkan: detection-only; no CAVDE PyTorch execution adapter.
- Multi-GPU: planning checks only; no distributed execution has been implemented or validated.

Current host baseline: Windows 11 x64, Python 3.13.13, PyTorch 2.12.1+cpu.

## Quick start

Install dependencies with UV:

```bash
uv sync
uv run python main.py --help
```

Common commands:

```bash
uv run python main.py train
uv run python main.py chat
uv run python main.py benchmark
uv run python main.py evaluate
uv run python main.py export
```

Training can update `checkpoints/vocab.json`; preserve or back up existing vocabulary and checkpoint files before training.

## Documentation

- [Installation and backend prerequisites](docs/installation.md)
- [Benchmark methodology and CPU baseline](docs/benchmark.md)
- [UGS compatibility audit and verification evidence](docs/UGS_COMPATIBILITY_AUDIT.md)
- [Architecture](docs/architecture.md)
- [Training](docs/training.md)
- [Inference](docs/inference.md)
- [Active UGS roadmap](docs/roadmap.md)

## Project safety rules

- `D:\CAVDE` is read-only.
- Preserve the one-to-one mapping between Original and Experimental Python file paths.
- Do not overwrite existing user vocabulary/checkpoint artifacts during tests.
- Do not edit the legacy `tasks/ROADMAP.md`.
- Do not commit, push, publish, or change remotes without explicit permission.
