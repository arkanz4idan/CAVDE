# Installation

## Base requirements

- Python 3.12 or newer.
- [UV](https://docs.astral.sh/uv/).
- A supported PyTorch build.
- Windows or Linux for the currently exercised project paths. macOS discovery code exists, but it has not been validated on a Mac.

Clone and install:

```bash
git clone https://github.com/arkanz4idan/CAVDE.git
cd CAVDE
uv sync
```

Run the application:

```bash
uv run python main.py --help
uv run python main.py train
uv run python main.py chat
uv run python main.py benchmark
uv run python main.py evaluate
```

Training scans the configured dataset directory and may update `checkpoints/vocab.json`. Back up user vocabulary/checkpoint files before training.

## UGS device configuration

In `cavde/config.py`:

- `device = "auto"` — select a device only after discovery and capability probes.
- `device = "cpu"` — explicitly request CPU.
- A backend/device such as `cuda` or `cuda:0` can be requested manually when it is detected and passes the probes.
- `allow_cpu_fallback = True` — permit automatic CPU fallback if no accelerator passes.

Manual requests fail clearly when the requested backend/device is missing, ambiguous, or fails capability probing. A detected GPU is not necessarily executable.

## Backend prerequisites and status

UGS does not install drivers or vendor runtimes. Install a backend only after checking the current official compatibility matrix for the exact GPU, operating system, driver, Python, and PyTorch build.

| Backend | Prerequisites | UGS status |
|---|---|---|
| CPU | Standard supported PyTorch build | Validated baseline and fallback |
| NVIDIA CUDA | Compatible NVIDIA GPU, supported driver, CUDA-enabled PyTorch build | Not validated on this host |
| AMD ROCm | Supported AMD GPU, supported Linux distribution/driver, ROCm-enabled PyTorch build | Not validated on this host |
| Intel XPU | Compatible Intel GPU, supported driver/runtime, PyTorch XPU build | Not available in the current PyTorch build |
| Apple MPS | Supported Mac hardware/OS and PyTorch MPS support | Not validated on macOS |
| DirectML | Windows, compatible graphics driver, optional `torch-directml` runtime | Optional runtime not detected on this host |
| Vulkan | Vulkan loader and GPU driver; `vulkaninfo` for inventory | Detection-only; no CAVDE PyTorch execution adapter |
| OpenCL | Compatible OpenCL implementation | Research-only; no execution adapter |

### Current verified host

- Windows 11 x64.
- Python 3.13.13.
- PyTorch 2.12.1+cpu.
- Intel UHD Graphics 770 is visible to the OS and Vulkan inventory.
- CPU capability probes pass.
- No accelerator is currently approved for CAVDE execution on this host.

The detailed device inventory, probe evidence, and limitations are recorded in [UGS Compatibility Audit](UGS_COMPATIBILITY_AUDIT.md).

## Quantization notes

- Dynamic INT8 inference quantization is CPU-only in the current implementation. Automatic device resolution chooses CPU for INT8.
- Experimental INT4 requires the optional TorchAO package and has not been validated in the recorded environment.
