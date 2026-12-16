from __future__ import annotations

import os
import sys
from dataclasses import dataclass, replace


@dataclass(frozen=True)
class MemorySnapshot:
    total_bytes: int | None
    available_bytes: int | None
    process_rss_bytes: int | None
    process_peak_rss_bytes: int | None

    @property
    def available_ratio(self) -> float | None:
        if not self.total_bytes or self.available_bytes is None:
            return None
        return self.available_bytes / self.total_bytes


class MemoryMonitor:
    """Best-effort system and process memory reporting without hard dependencies."""

    @staticmethod
    def _windows_memory():
        import ctypes
        from ctypes import wintypes

        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", wintypes.DWORD),
                ("dwMemoryLoad", wintypes.DWORD),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        status = MEMORYSTATUSEX()
        status.dwLength = ctypes.sizeof(status)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            raise ctypes.WinError(ctypes.get_last_error())

        counters = PROCESS_MEMORY_COUNTERS()
        counters.cb = ctypes.sizeof(counters)
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        psapi = ctypes.WinDLL("psapi", use_last_error=True)
        kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        psapi.GetProcessMemoryInfo.argtypes = [
            wintypes.HANDLE,
            ctypes.POINTER(PROCESS_MEMORY_COUNTERS),
            wintypes.DWORD,
        ]
        psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
        if not psapi.GetProcessMemoryInfo(
            kernel32.GetCurrentProcess(),
            ctypes.byref(counters),
            counters.cb,
        ):
            raise ctypes.WinError(ctypes.get_last_error())

        return (
            int(status.ullTotalPhys),
            int(status.ullAvailPhys),
            int(counters.WorkingSetSize),
            int(counters.PeakWorkingSetSize),
        )

    @staticmethod
    def _proc_memory():
        total = available = rss = peak = None
        meminfo = "/proc/meminfo"
        if os.path.exists(meminfo):
            values = {}
            with open(meminfo, "r", encoding="ascii") as file:
                for line in file:
                    key, raw = line.split(":", 1)
                    if key in {"MemTotal", "MemAvailable"}:
                        values[key] = int(raw.strip().split()[0]) * 1024
            total = values.get("MemTotal")
            available = values.get("MemAvailable")

        statm = "/proc/self/statm"
        if os.path.exists(statm):
            pages = int(open(statm, "r", encoding="ascii").read().split()[1])
            rss = pages * os.sysconf("SC_PAGE_SIZE")

        try:
            import resource
            peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            peak = int(peak if sys.platform == "darwin" else peak * 1024)
        except (ImportError, AttributeError, OSError):
            pass

        return total, available, rss, peak

    @classmethod
    def snapshot(cls) -> MemorySnapshot:
        try:
            values = cls._windows_memory() if os.name == "nt" else cls._proc_memory()
        except (OSError, AttributeError, ImportError):
            values = (None, None, None, None)

        return MemorySnapshot(*values)

    @staticmethod
    def model_storage_bytes(model) -> int:
        """Estimate parameter storage, including packed dynamic-quantized weights."""
        total = sum(
            parameter.numel() * parameter.element_size()
            for parameter in model.parameters()
        )

        for module in model.modules():
            weight_getter = getattr(module, "weight", None)
            if not callable(weight_getter):
                continue
            try:
                weight = weight_getter()
            except (RuntimeError, TypeError):
                continue
            if getattr(weight, "is_quantized", False):
                total += weight.numel() * weight.element_size()

        return total


@dataclass(frozen=True, slots=True)
class DeviceInfo:
    """One physical device paired with one candidate execution backend."""

    id: str
    kind: str
    name: str
    vendor: str | None
    backend: str
    device_index: int | None
    hardware_status: str
    runtime_status: str
    execution_status: str
    memory_total_bytes: int | None = None
    memory_available_bytes: int | None = None
    diagnostics: tuple[str, ...] = ()


class DeviceDiscovery:
    """Best-effort hardware and framework-backend inventory.

    Discovery does not execute model operations. A runtime_available device
    still requires the Phase 3 capability probe before it can be selected.
    """

    BACKENDS = ("cuda", "rocm", "xpu", "mps", "directml", "vulkan")

    @classmethod
    def discover(cls) -> list[DeviceInfo]:
        import platform

        cpu_name = platform.processor() or platform.machine() or "CPU"
        cpu_memory = MemoryMonitor.snapshot()
        devices = [
            DeviceInfo(
                id="cpu:0",
                kind="cpu",
                name=cpu_name,
                vendor=platform.system() or None,
                backend="cpu",
                device_index=0,
                hardware_status="detected",
                runtime_status="runtime_available",
                execution_status="not_tested",
                memory_total_bytes=cpu_memory.total_bytes,
                memory_available_bytes=cpu_memory.available_bytes,
                diagnostics=("CPU is the mandatory baseline device.",),
            )
        ]

        hardware, hardware_diagnostics = cls._discover_hardware()
        framework_devices, framework_diagnostics = cls._discover_framework_devices()
        vulkan_names, vulkan_diagnostics = cls._discover_vulkan_devices()

        # Preserve discovery errors even when CPU is the only available record.
        cpu = devices[0]
        devices[0] = replace(
            cpu,
            diagnostics=tuple(dict.fromkeys((
                *cpu.diagnostics,
                *hardware_diagnostics,
                *framework_diagnostics,
                *vulkan_diagnostics,
            ))),
        )

        # If OS enumeration is unavailable, retain devices enumerated by the
        # framework rather than silently dropping usable runtime devices.
        if not hardware:
            hardware = [
                {
                    "name": item["name"],
                    "vendor": item.get("vendor"),
                    "memory_total_bytes": item.get("memory_total_bytes"),
                    "device_index": item.get("index"),
                    "source": f"PyTorch {item['backend']} enumeration",
                }
                for item in framework_devices
            ]

        matched_framework_ids: set[tuple[str, int]] = set()

        for hw_index, hardware_device in enumerate(hardware):
            name = hardware_device["name"]
            vendor = hardware_device.get("vendor")
            candidates = cls._candidate_backends()

            if not candidates:
                devices.append(
                    DeviceInfo(
                        id=f"gpu{hw_index}:none",
                        kind="accelerator",
                        name=name,
                        vendor=vendor,
                        backend="none",
                        device_index=hardware_device.get("device_index", hw_index),
                        hardware_status="detected",
                        runtime_status="not_detected",
                        execution_status="detected_only",
                        memory_total_bytes=hardware_device.get("memory_total_bytes"),
                        diagnostics=(
                            "Physical GPU detected; no applicable execution adapter was identified.",
                            *hardware_diagnostics,
                            *(
                                (hardware_device["memory_note"],)
                                if hardware_device.get("memory_note")
                                else ()
                            ),
                        ),
                    )
                )
                continue

            for backend in candidates:
                compatible, reason = cls._backend_compatibility(
                    backend, vendor
                )
                runtime = None
                if compatible:
                    runtime = cls._match_framework_device(
                        hardware_device,
                        framework_devices,
                        backend,
                        len(hardware),
                    )

                if not compatible:
                    runtime_status = "unsupported"
                    execution_status = "unsupported"
                    runtime_name = name
                    total = hardware_device.get("memory_total_bytes")
                    available = None
                    diagnostics = [reason]
                elif runtime is not None:
                    matched_framework_ids.add((backend, runtime["index"]))
                    diagnostics = [
                        f"Framework runtime enumerated this device through {backend}."
                    ]
                    runtime_status = "runtime_available"
                    execution_status = "not_tested"
                    runtime_name = runtime.get("name") or name
                    total = (
                        runtime.get("memory_total_bytes")
                        or hardware_device.get("memory_total_bytes")
                    )
                    available = runtime.get("memory_available_bytes")
                else:
                    runtime_name = name
                    total = hardware_device.get("memory_total_bytes")
                    available = None
                    execution_status = "detected_only"
                    if backend == "vulkan" and any(
                        cls._names_match(name, vulkan_name)
                        for vulkan_name in vulkan_names
                    ):
                        runtime_status = "detected_only"
                        diagnostics = [
                            "Vulkan loader enumerated this GPU, but no PyTorch Vulkan execution adapter is registered."
                        ]
                    else:
                        runtime_status = "not_detected"
                        diagnostics = [
                            f"Physical hardware is visible, but {backend} did not enumerate an executable device; "
                            "the framework build, runtime, or driver may be unavailable."
                        ]

                diagnostics.extend(hardware_diagnostics)
                diagnostics.extend(framework_diagnostics)
                if hardware_device.get("memory_note"):
                    diagnostics.append(hardware_device["memory_note"])
                if vulkan_diagnostics and backend == "vulkan":
                    diagnostics.extend(vulkan_diagnostics)

                devices.append(
                    DeviceInfo(
                        id=f"gpu{hw_index}:{backend}",
                        kind="accelerator",
                        name=runtime_name,
                        vendor=vendor,
                        backend=backend,
                        device_index=runtime.get("index") if runtime else hardware_device.get(
                            "device_index", hw_index
                        ),
                        hardware_status="detected",
                        runtime_status=runtime_status,
                        execution_status=execution_status,
                        memory_total_bytes=total,
                        memory_available_bytes=available,
                        diagnostics=tuple(dict.fromkeys(diagnostics)),
                    )
                )

        # Keep framework-enumerated devices that could not be matched safely
        # to OS inventory. Never guess a mapping across multiple GPUs.
        for item in framework_devices:
            key = (item["backend"], item["index"])
            if key in matched_framework_ids:
                continue
            if any(
                cls._names_match(item["name"], hw["name"])
                for hw in hardware
            ):
                continue
            devices.append(
                DeviceInfo(
                    id=f"{item['backend']}:{item['index']}",
                    kind="accelerator",
                    name=item["name"],
                    vendor=item.get("vendor"),
                    backend=item["backend"],
                    device_index=item["index"],
                    hardware_status="detected",
                    runtime_status="runtime_available",
                    execution_status="not_tested",
                    memory_total_bytes=item.get("memory_total_bytes"),
                    memory_available_bytes=item.get("memory_available_bytes"),
                    diagnostics=(
                        "Framework runtime enumerated this device; OS hardware name could not be matched.",
                    ),
                )
            )

        return devices

    @staticmethod
    def _vendor_from_pci_id(value: str) -> str | None:
        value = value.upper()
        if "VEN_8086" in value or value.endswith("8086"):
            return "Intel"
        if "VEN_10DE" in value or value.endswith("10DE"):
            return "NVIDIA"
        if "VEN_1002" in value or value.endswith("1002"):
            return "AMD"
        if "VEN_106B" in value:
            return "Apple"
        return None

    @classmethod
    def _discover_hardware(cls) -> tuple[list[dict], tuple[str, ...]]:
        import os
        import sys

        try:
            if os.name == "nt":
                return cls._discover_windows_hardware(), ()
            if sys.platform.startswith("linux"):
                return cls._discover_linux_hardware(), ()
            if sys.platform == "darwin":
                return cls._discover_macos_hardware(), ()
        except Exception as error:
            return [], (f"OS GPU enumeration failed: {type(error).__name__}: {error}",)

        return [], (f"No hardware enumerator is implemented for {sys.platform}.",)

    @classmethod
    def _discover_windows_hardware(cls) -> list[dict]:
        import winreg

        registry_path = (
            r"SYSTEM\CurrentControlSet\Control\Class"
            r"\{4d36e968-e325-11ce-bfc1-08002be10318}"
        )
        found = []
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, registry_path) as root:
            subkey_count = winreg.QueryInfoKey(root)[0]
            for position in range(subkey_count):
                try:
                    subkey_name = winreg.EnumKey(root, position)
                    with winreg.OpenKey(root, subkey_name) as key:
                        values = {}
                        for value_name in (
                            "DriverDesc",
                            "ProviderName",
                            "MatchingDeviceId",
                            "HardwareInformation.AdapterString",
                            "HardwareInformation.qwMemorySize",
                            "HardwareInformation.MemorySize",
                        ):
                            try:
                                values[value_name] = winreg.QueryValueEx(
                                    key, value_name
                                )[0]
                            except OSError:
                                pass

                    matching_id = str(values.get("MatchingDeviceId", ""))
                    adapter_name = values.get(
                        "DriverDesc",
                        values.get("HardwareInformation.AdapterString", ""),
                    )
                    if isinstance(adapter_name, bytes):
                        adapter_name = adapter_name.decode(
                            "utf-16-le", errors="ignore"
                        ).rstrip("\x00")
                    if not adapter_name or "VEN_" not in matching_id.upper():
                        continue

                    memory = values.get("HardwareInformation.qwMemorySize")
                    if memory is None:
                        memory = values.get("HardwareInformation.MemorySize")
                    if isinstance(memory, bytes):
                        memory = int.from_bytes(memory, "little", signed=False)
                    if not isinstance(memory, int) or memory <= 0:
                        memory = None

                    vendor = cls._vendor_from_pci_id(matching_id) or values.get(
                        "ProviderName"
                    )
                    memory_note = None
                    adapter_name_lower = str(adapter_name).casefold()
                    if vendor == "Intel" and (
                        "uhd graphics" in adapter_name_lower
                        or "iris" in adapter_name_lower
                    ):
                        memory = None
                        memory_note = (
                            "Integrated graphics shares system memory; the registry adapter-memory value "
                            "is not treated as total usable GPU memory."
                        )

                    found.append(
                        {
                            "name": str(adapter_name),
                            "vendor": vendor,
                            "memory_total_bytes": memory,
                            "memory_note": memory_note,
                            "device_index": len(found),
                            "source": "Windows display-adapter registry",
                        }
                    )
                except OSError:
                    continue
        return found

    @classmethod
    def _discover_linux_hardware(cls) -> list[dict]:
        from pathlib import Path

        found = []
        for device_path in sorted(Path("/sys/class/drm").glob("card[0-9]*/device")):
            try:
                vendor_id = (device_path / "vendor").read_text().strip()
                device_id = (device_path / "device").read_text().strip()
            except OSError:
                continue

            vendor = cls._vendor_from_pci_id(vendor_id)
            driver = "unknown"
            driver_link = device_path / "driver"
            try:
                driver = driver_link.resolve().name
            except OSError:
                pass

            name_file = device_path / "product_name"
            try:
                name = name_file.read_text().strip()
            except OSError:
                name = f"{vendor or 'Unknown'} GPU (PCI {device_id}, {driver})"

            memory = None
            for memory_file in (
                device_path / "mem_info_vram_total",
            ):
                try:
                    memory = int(memory_file.read_text().strip())
                    if memory > 0:
                        break
                except (OSError, ValueError):
                    continue

            found.append(
                {
                    "name": name,
                    "vendor": vendor,
                    "memory_total_bytes": memory,
                    "device_index": len(found),
                    "source": "Linux DRM/sysfs",
                }
            )
        return found

    @classmethod
    def _discover_macos_hardware(cls) -> list[dict]:
        import json
        import subprocess

        result = subprocess.run(
            ["system_profiler", "SPDisplaysDataType", "-json"],
            capture_output=True,
            text=True,
            timeout=8,
            check=False,
        )
        if result.returncode != 0:
            return []

        payload = json.loads(result.stdout)
        found = []
        for group in payload.get("SPDisplaysDataType", []):
            name = group.get("sppci_model") or group.get("_name")
            if not name:
                continue
            vendor = group.get("spdisplays_vendor") or "Apple"
            memory = None
            raw_memory = group.get("spdisplays_vram")
            if isinstance(raw_memory, str):
                import re
                match = re.search(r"(\d+)\s*(GB|MB)", raw_memory, re.IGNORECASE)
                if match:
                    multiplier = 1024 ** 3 if match.group(2).upper() == "GB" else 1024 ** 2
                    memory = int(match.group(1)) * multiplier
            found.append(
                {
                    "name": name,
                    "vendor": vendor,
                    "memory_total_bytes": memory,
                    "device_index": len(found),
                    "source": "macOS system_profiler",
                }
            )
        return found

    @classmethod
    def _discover_framework_devices(cls) -> tuple[list[dict], tuple[str, ...]]:
        import importlib.util

        found = []
        diagnostics = []
        try:
            import torch
        except Exception as error:
            return [], (f"PyTorch import failed during backend discovery: {error}",)

        hip_build = getattr(torch.version, "hip", None)

        try:
            if torch.cuda.is_available():
                backend = "rocm" if hip_build else "cuda"
                for index in range(torch.cuda.device_count()):
                    properties = torch.cuda.get_device_properties(index)
                    total = getattr(properties, "total_memory", None)
                    available = None
                    try:
                        free, _ = torch.cuda.mem_get_info(index)
                        available = int(free)
                    except Exception:
                        pass
                    found.append(
                        {
                            "backend": backend,
                            "index": index,
                            "name": torch.cuda.get_device_name(index),
                            "vendor": "AMD" if hip_build else "NVIDIA",
                            "memory_total_bytes": int(total) if total else None,
                            "memory_available_bytes": available,
                        }
                    )
        except Exception as error:
            diagnostics.append(f"CUDA/ROCm enumeration failed: {error}")

        try:
            xpu = getattr(torch, "xpu", None)
            if xpu is not None and xpu.is_available():
                for index in range(xpu.device_count()):
                    properties = xpu.get_device_properties(index)
                    total = getattr(properties, "total_memory", None)
                    name_getter = getattr(xpu, "get_device_name", None)
                    name = name_getter(index) if callable(name_getter) else f"Intel XPU {index}"
                    available = None
                    memory_getter = getattr(xpu, "mem_get_info", None)
                    if callable(memory_getter):
                        try:
                            free, _ = memory_getter(index)
                            available = int(free)
                        except Exception:
                            pass
                    found.append(
                        {
                            "backend": "xpu",
                            "index": index,
                            "name": name,
                            "vendor": "Intel",
                            "memory_total_bytes": int(total) if total else None,
                            "memory_available_bytes": available,
                        }
                    )
        except Exception as error:
            diagnostics.append(f"Intel XPU enumeration failed: {error}")

        try:
            mps = getattr(getattr(torch, "backends", None), "mps", None)
            if mps is not None and mps.is_available():
                found.append(
                    {
                        "backend": "mps",
                        "index": 0,
                        "name": "Apple Metal GPU",
                        "vendor": "Apple",
                        "memory_total_bytes": None,
                        "memory_available_bytes": None,
                    }
                )
        except Exception as error:
            diagnostics.append(f"Apple MPS enumeration failed: {error}")

        try:
            if importlib.util.find_spec("torch_directml") is not None:
                import torch_directml

                count_getter = getattr(torch_directml, "device_count", None)
                count = int(count_getter()) if callable(count_getter) else 1
                name_getter = getattr(torch_directml, "device_name", None)
                for index in range(max(count, 0)):
                    name = (
                        name_getter(index)
                        if callable(name_getter)
                        else f"DirectML device {index}"
                    )
                    found.append(
                        {
                            "backend": "directml",
                            "index": index,
                            "name": str(name),
                            "vendor": None,
                            "memory_total_bytes": None,
                            "memory_available_bytes": None,
                        }
                    )
        except Exception as error:
            diagnostics.append(f"DirectML enumeration failed: {error}")

        return found, tuple(diagnostics)

    @staticmethod
    def _discover_vulkan_devices() -> tuple[list[str], tuple[str, ...]]:
        import os
        import re
        import shutil
        import subprocess
        from pathlib import Path

        executable = shutil.which("vulkaninfo")
        if executable is None and os.name == "nt":
            executable = str(Path(os.environ.get("WINDIR", r"C:\Windows")) / "System32" / "vulkaninfo.exe")
            if not Path(executable).is_file():
                executable = None
        if executable is None:
            return [], ("vulkaninfo utility was not found.",)

        try:
            result = subprocess.run(
                [executable, "--summary"],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
        except Exception as error:
            return [], (f"Vulkan enumeration failed: {error}",)

        output = (result.stdout or "") + "\n" + (result.stderr or "")
        names = re.findall(r"deviceName\s*=\s*(.+)", output)
        if result.returncode != 0 and not names:
            return [], ("vulkaninfo did not return a usable device list.",)
        return [name.strip() for name in names], ()

    @classmethod
    def _candidate_backends(cls) -> list[str]:
        # Emit a status for every planned backend so unsupported platforms and
        # missing runtimes are visible rather than silently omitted.
        return list(cls.BACKENDS)

    @staticmethod
    def _backend_compatibility(
        backend: str,
        vendor: str | None,
    ) -> tuple[bool, str]:
        import sys

        vendor_key = (vendor or "").lower()
        if backend == "cuda":
            if "nvidia" not in vendor_key:
                return False, "CUDA is not applicable to this non-NVIDIA device."
            if sys.platform not in {"win32", "linux"}:
                return False, "The CUDA adapter is not supported on this operating system."
        elif backend == "rocm":
            if "amd" not in vendor_key and "advanced micro" not in vendor_key:
                return False, "ROCm is not applicable to this non-AMD device."
            if not sys.platform.startswith("linux"):
                return False, "The PyTorch ROCm adapter is Linux-only."
        elif backend == "xpu":
            if "intel" not in vendor_key:
                return False, "Intel XPU is not applicable to this non-Intel device."
            if sys.platform not in {"win32", "linux"}:
                return False, "The Intel XPU adapter is not supported on this operating system."
        elif backend == "mps":
            if sys.platform != "darwin" or "apple" not in vendor_key:
                return False, "Apple MPS requires supported Apple hardware on macOS."
        elif backend == "directml":
            if sys.platform != "win32":
                return False, "The DirectML adapter is available only on Windows."
        elif backend == "vulkan":
            return True, "Vulkan is an optional runtime candidate."
        else:
            return False, f"Unknown backend: {backend}."

        return True, f"{backend} is a candidate for this device and platform."

    @staticmethod
    def _names_match(left: str, right: str) -> bool:
        normalize = lambda value: "".join(
            character.lower()
            for character in value
            if character.isalnum()
        )
        a = normalize(left)
        b = normalize(right)
        return bool(a and b and (a in b or b in a))

    @classmethod
    def _match_framework_device(
        cls,
        hardware_device: dict,
        framework_devices: list[dict],
        backend: str,
        hardware_count: int,
    ) -> dict | None:
        candidates = [
            item for item in framework_devices
            if item["backend"] == backend
        ]
        for item in candidates:
            if cls._names_match(item["name"], hardware_device["name"]):
                return item
        if hardware_count == 1 and len(candidates) == 1:
            return candidates[0]
        return None



@dataclass(frozen=True, slots=True)
class CapabilityReport:
    """Results from bounded runtime and CAVDE-operation probes."""

    device_id: str
    backend: str
    status: str
    supported_dtypes: tuple[str, ...]
    operation_results: tuple[tuple[str, str, str | None], ...]
    memory_query_available: bool
    diagnostics: tuple[str, ...]

    @property
    def usable(self) -> bool:
        return self.status in {"probe_passed", "partial"}


class DeviceCapabilityProbe:
    """Run small, bounded probes before a device can be considered usable."""

    DTYPES = (
        ("fp32", "float32"),
        ("fp16", "float16"),
        ("bf16", "bfloat16"),
    )
    REQUIRED_OPERATIONS = (
        "allocation_transfer",
        "synchronization",
        "matrix_multiplication",
        "attention_manual",
    )

    @classmethod
    def probe(cls, device: DeviceInfo) -> CapabilityReport:
        if device.backend != "cpu" and device.runtime_status != "runtime_available":
            reason = (
                device.diagnostics
                or (f"{device.backend} runtime is not available; execution probe skipped.",)
            )
            return CapabilityReport(
                device_id=device.id,
                backend=device.backend,
                status="unusable",
                supported_dtypes=(),
                operation_results=(
                    ("allocation_transfer", "not_tested", None),
                    ("synchronization", "not_tested", None),
                    ("matrix_multiplication", "not_tested", None),
                    ("attention_manual", "not_tested", None),
                    ("attention_sdpa", "not_tested", None),
                ),
                memory_query_available=False,
                diagnostics=tuple(reason),
            )

        try:
            import gc
            import importlib
            import torch
            import torch.nn.functional as functional
        except Exception as error:
            return cls._failed_report(
                device,
                f"PyTorch import failed during capability probing: {type(error).__name__}: {error}",
            )

        target = None
        directml_module = None
        diagnostics: list[str] = []
        results: dict[str, tuple[str, str | None]] = {}
        supported_dtypes: list[str] = []
        tensors = []

        try:
            if device.backend == "cpu":
                target = torch.device("cpu")
            elif device.backend in {"cuda", "rocm"}:
                target = torch.device(f"cuda:{device.device_index or 0}")
            elif device.backend == "xpu":
                target = torch.device(f"xpu:{device.device_index or 0}")
            elif device.backend == "mps":
                target = torch.device("mps")
            elif device.backend == "directml":
                directml_module = importlib.import_module("torch_directml")
                target = directml_module.device(device.device_index or 0)
            else:
                return cls._failed_report(
                    device,
                    f"No executable PyTorch adapter exists for backend '{device.backend}'.",
                )

            # Allocation and host-to-device transfer use only tiny tensors.
            try:
                host_tensor = torch.ones((4, 4), dtype=torch.float32, device="cpu")
                tensor = host_tensor.to(target)
                tensors.extend((host_tensor, tensor))
                results["allocation_transfer"] = (
                    "passed" if tuple(tensor.shape) == (4, 4) else "failed",
                    None,
                )
            except Exception as error:
                results["allocation_transfer"] = ("failed", str(error))

            # Synchronization is explicit for asynchronous accelerator runtimes.
            try:
                if device.backend == "cpu":
                    pass
                elif device.backend in {"cuda", "rocm"}:
                    torch.cuda.synchronize(device.device_index or 0)
                elif device.backend == "xpu":
                    torch.xpu.synchronize(device.device_index or 0)
                elif device.backend == "mps":
                    torch.mps.synchronize()
                elif device.backend == "directml":
                    sync = getattr(directml_module, "synchronize", None)
                    if not callable(sync):
                        raise NotImplementedError(
                            "torch_directml does not expose a synchronization function."
                        )
                    sync(target)
                results["synchronization"] = ("passed", None)
            except NotImplementedError as error:
                results["synchronization"] = ("not_tested", str(error))
                diagnostics.append(str(error))
            except Exception as error:
                results["synchronization"] = ("failed", str(error))

            # Matrix multiplication is the minimum representative tensor operation.
            try:
                left = torch.ones((8, 8), dtype=torch.float32, device=target)
                right = torch.ones((8, 8), dtype=torch.float32, device=target)
                product = left @ right
                if tuple(product.shape) != (8, 8) or not bool(torch.isfinite(product).all().item()):
                    raise RuntimeError("Matrix multiplication returned an invalid result.")
                tensors.extend((left, right, product))
                results["matrix_multiplication"] = ("passed", None)
                supported_dtypes.append("fp32")
            except Exception as error:
                results["matrix_multiplication"] = ("failed", str(error))

            # Test each precision independently; unsupported optional dtypes do
            # not prevent the remaining precision probes from running.
            dtype_map = {
                "fp32": torch.float32,
                "fp16": torch.float16,
                "bf16": torch.bfloat16,
            }
            for dtype_name, _ in cls.DTYPES:
                if dtype_name == "fp32":
                    if "fp32" in supported_dtypes:
                        continue
                try:
                    left = torch.ones((8, 8), dtype=dtype_map[dtype_name], device=target)
                    right = torch.ones((8, 8), dtype=dtype_map[dtype_name], device=target)
                    result = left @ right
                    result_cpu = result.to("cpu")
                    if not bool(torch.isfinite(result_cpu).all().item()):
                        raise RuntimeError(f"{dtype_name} matrix multiplication returned non-finite values.")
                    tensors.extend((left, right, result, result_cpu))
                    if dtype_name != "fp32":
                        with torch.autocast(
                            device_type=target.type,
                            dtype=dtype_map[dtype_name],
                        ):
                            autocast_left = torch.ones((8, 8), dtype=torch.float32, device=target)
                            autocast_right = torch.ones((8, 8), dtype=torch.float32, device=target)
                            autocast_result = autocast_left @ autocast_right
                        autocast_cpu = autocast_result.to("cpu")
                        if not bool(torch.isfinite(autocast_cpu).all().item()):
                            raise RuntimeError(f"{dtype_name} autocast returned non-finite values.")
                        tensors.extend((autocast_left, autocast_right, autocast_result, autocast_cpu))
                    supported_dtypes.append(dtype_name)
                except Exception as error:
                    diagnostics.append(f"{dtype_name} probe failed: {type(error).__name__}: {error}")

            # Exercise both the project's manual attention fallback and SDPA.
            try:
                query = torch.randn((1, 2, 4, 8), dtype=torch.float32, device=target)
                key = torch.randn((1, 2, 4, 8), dtype=torch.float32, device=target)
                value = torch.randn((1, 2, 4, 8), dtype=torch.float32, device=target)
                scores = (query @ key.transpose(-2, -1)) / (8 ** 0.5)
                causal = torch.ones((4, 4), dtype=torch.bool, device=target).tril()
                scores = scores.masked_fill(~causal, float("-inf"))
                manual = torch.softmax(scores, dim=-1) @ value
                manual_cpu = manual.to("cpu")
                if not bool(torch.isfinite(manual_cpu).all().item()):
                    raise RuntimeError("Manual attention returned non-finite values.")
                tensors.extend((query, key, value, scores, manual, manual_cpu))
                results["attention_manual"] = ("passed", None)
            except Exception as error:
                results["attention_manual"] = ("failed", str(error))

            if hasattr(functional, "scaled_dot_product_attention"):
                try:
                    sdpa = functional.scaled_dot_product_attention(
                        query,
                        key,
                        value,
                        dropout_p=0.0,
                        is_causal=True,
                    )
                    sdpa_cpu = sdpa.to("cpu")
                    if not bool(torch.isfinite(sdpa_cpu).all().item()):
                        raise RuntimeError("SDPA returned non-finite values.")
                    tensors.extend((sdpa, sdpa_cpu))
                    results["attention_sdpa"] = ("passed", None)
                except Exception as error:
                    results["attention_sdpa"] = ("failed", str(error))
            else:
                results["attention_sdpa"] = (
                    "not_tested",
                    "This PyTorch build does not expose scaled_dot_product_attention.",
                )

            memory_available = cls._probe_memory_query(device, torch, diagnostics)
            required_passed = all(
                results.get(name, ("failed", None))[0] == "passed"
                for name in cls.REQUIRED_OPERATIONS
            )
            if not required_passed:
                status = "failed"
            elif (
                len(supported_dtypes) == len(cls.DTYPES)
                and results.get("attention_sdpa", ("not_tested", None))[0] == "passed"
            ):
                status = "probe_passed"
            else:
                status = "partial"

            for operation, (state, detail) in results.items():
                if detail:
                    diagnostics.append(f"{operation}: {detail}")

            return CapabilityReport(
                device_id=device.id,
                backend=device.backend,
                status=status,
                supported_dtypes=tuple(
                    name for name, _ in cls.DTYPES if name in supported_dtypes
                ),
                operation_results=tuple(
                    (name, state, detail)
                    for name, (state, detail) in results.items()
                ),
                memory_query_available=memory_available,
                diagnostics=tuple(diagnostics),
            )
        except Exception as error:
            return cls._failed_report(
                device,
                f"Unexpected capability probe error: {type(error).__name__}: {error}",
            )
        finally:
            tensors.clear()
            gc.collect()

    @staticmethod
    def _probe_memory_query(device: DeviceInfo, torch, diagnostics: list[str]) -> bool:
        try:
            if device.backend == "cpu":
                snapshot = MemoryMonitor.snapshot()
                return snapshot.total_bytes is not None and snapshot.available_bytes is not None
            if device.backend in {"cuda", "rocm"}:
                free, total = torch.cuda.mem_get_info(device.device_index or 0)
                return int(free) >= 0 and int(total) > 0
            if device.backend == "xpu":
                getter = getattr(torch.xpu, "mem_get_info", None)
                if callable(getter):
                    free, total = getter(device.device_index or 0)
                    return int(free) >= 0 and int(total) > 0
            diagnostics.append(f"Reliable memory query is not exposed for {device.backend}.")
        except Exception as error:
            diagnostics.append(f"Memory query failed: {type(error).__name__}: {error}")
        return False

    @staticmethod
    def _failed_report(device: DeviceInfo, message: str) -> CapabilityReport:
        operations = (
            "allocation_transfer",
            "synchronization",
            "matrix_multiplication",
            "attention_manual",
            "attention_sdpa",
        )
        return CapabilityReport(
            device_id=device.id,
            backend=device.backend,
            status="failed",
            supported_dtypes=(),
            operation_results=tuple((name, "failed", message) for name in operations),
            memory_query_available=False,
            diagnostics=(message,),
        )



@dataclass(frozen=True, slots=True)
class DeviceSelection:
    """Deterministic device-selection result with explicit fallback metadata."""

    selected_device: DeviceInfo | None
    mode: str
    requested_device: str | None
    fallback_used: bool
    diagnostics: tuple[str, ...]

    @property
    def success(self) -> bool:
        return self.selected_device is not None


class DeviceSelector:
    """Select only devices whose required capability probes have passed."""

    @staticmethod
    def _report_operations(report: CapabilityReport) -> dict[str, str]:
        return {
            name: state
            for name, state, _ in report.operation_results
        }

    @classmethod
    def _is_eligible(
        cls,
        device: DeviceInfo,
        report: CapabilityReport | None,
        required_dtype: str,
        require_sdpa: bool,
    ) -> tuple[bool, str]:
        if report is None:
            return False, "No capability report exists for this device."
        if report.status not in {"probe_passed", "partial"}:
            return False, f"Capability status is {report.status}, not usable."
        if required_dtype not in report.supported_dtypes:
            return False, f"Required precision {required_dtype} did not pass probing."

        operations = cls._report_operations(report)
        required = (
            "allocation_transfer",
            "synchronization",
            "matrix_multiplication",
            "attention_manual",
        )
        failed = [name for name in required if operations.get(name) != "passed"]
        if failed:
            return False, f"Required operations did not pass: {', '.join(failed)}."
        if require_sdpa and operations.get("attention_sdpa") != "passed":
            return False, "SDPA is required by the selection request but did not pass."
        return True, "Required operations and precision passed."

    @classmethod
    def select(
        cls,
        devices: list[DeviceInfo],
        reports: list[CapabilityReport],
        *,
        requested_device: str | None = None,
        required_dtype: str = "fp32",
        require_sdpa: bool = True,
        allow_cpu_fallback: bool = True,
    ) -> DeviceSelection:
        reports_by_id = {report.device_id: report for report in reports}
        diagnostics: list[str] = []

        if requested_device is not None:
            matches = [
                device for device in devices
                if (
                    device.id == requested_device
                    or device.backend == requested_device
                    or (device.backend + ":" + str(device.device_index)) == requested_device
                )
            ]
            if len(matches) != 1:
                reason = (
                    f"Manual device request '{requested_device}' is ambiguous."
                    if matches
                    else f"Manual device request '{requested_device}' was not found."
                )
                return DeviceSelection(
                    selected_device=None,
                    mode="manual",
                    requested_device=requested_device,
                    fallback_used=False,
                    diagnostics=(reason,),
                )

            device = matches[0]
            eligible, reason = cls._is_eligible(
                device,
                reports_by_id.get(device.id),
                required_dtype,
                require_sdpa,
            )
            if not eligible:
                return DeviceSelection(
                    selected_device=None,
                    mode="manual",
                    requested_device=requested_device,
                    fallback_used=False,
                    diagnostics=(
                        f"Manual device '{requested_device}' was rejected: {reason}",
                    ),
                )
            return DeviceSelection(
                selected_device=device,
                mode="manual",
                requested_device=requested_device,
                fallback_used=False,
                diagnostics=(f"Manual device '{device.id}' selected. {reason}",),
            )

        eligible_devices = []
        cpu_device = None
        for device in devices:
            if device.kind == "cpu":
                cpu_device = device
            eligible, reason = cls._is_eligible(
                device,
                reports_by_id.get(device.id),
                required_dtype,
                require_sdpa,
            )
            if eligible:
                eligible_devices.append(device)
            else:
                diagnostics.append(f"{device.id} rejected: {reason}")

        accelerators = [
            device for device in eligible_devices
            if device.kind != "cpu"
        ]
        if accelerators:
            selected = max(
                accelerators,
                key=lambda item: (
                    reports_by_id[item.id].status == "probe_passed",
                    len(reports_by_id[item.id].supported_dtypes),
                    item.memory_available_bytes
                    if item.memory_available_bytes is not None
                    else -1,
                    item.memory_total_bytes
                    if item.memory_total_bytes is not None
                    else -1,
                    item.id,
                ),
            )
            diagnostics.append(
                f"Selected {selected.id} by verified capability and available-memory ranking."
            )
            return DeviceSelection(
                selected_device=selected,
                mode="auto",
                requested_device=None,
                fallback_used=False,
                diagnostics=tuple(diagnostics),
            )

        if cpu_device is not None and allow_cpu_fallback:
            cpu_eligible, cpu_reason = cls._is_eligible(
                cpu_device,
                reports_by_id.get(cpu_device.id),
                required_dtype,
                require_sdpa,
            )
            if cpu_eligible:
                diagnostics.append(
                    f"No eligible accelerator was found; CPU fallback selected. {cpu_reason}"
                )
                return DeviceSelection(
                    selected_device=cpu_device,
                    mode="auto",
                    requested_device=None,
                    fallback_used=True,
                    diagnostics=tuple(diagnostics),
                )

        diagnostics.append(
            "No device passed the requested capability requirements; no device was selected."
        )
        return DeviceSelection(
            selected_device=None,
            mode="auto",
            requested_device=None,
            fallback_used=False,
            diagnostics=tuple(diagnostics),
        )



@dataclass(frozen=True, slots=True)
class DeviceMetrics:
    """Best-effort per-device metrics; unavailable values remain None."""

    device_id: str
    memory_total_bytes: int | None
    memory_available_bytes: int | None
    memory_allocated_bytes: int | None
    memory_reserved_bytes: int | None
    utilization_percent: float | None
    temperature_celsius: float | None
    diagnostics: tuple[str, ...] = ()


class DeviceMonitor:
    """Query only metrics exposed by reliable framework or vendor APIs."""

    @staticmethod
    def synchronize(device: DeviceInfo) -> None:
        import torch

        if device.backend == "cpu":
            return
        if device.backend in {"cuda", "rocm"}:
            torch.cuda.synchronize(device.device_index or 0)
        elif device.backend == "xpu":
            torch.xpu.synchronize(device.device_index or 0)
        elif device.backend == "mps":
            torch.mps.synchronize()
        elif device.backend == "directml":
            try:
                import torch_directml
            except ImportError as error:
                raise RuntimeError("DirectML runtime is no longer available.") from error
            sync = getattr(torch_directml, "synchronize", None)
            if not callable(sync):
                raise RuntimeError("DirectML does not expose a synchronization API.")
            sync(torch_directml.device(device.device_index or 0))
        else:
            raise RuntimeError(f"No synchronization adapter exists for {device.backend}.")

    @classmethod
    def snapshot(cls, device: DeviceInfo) -> DeviceMetrics:
        import torch

        total = available = allocated = reserved = None
        utilization = temperature = None
        diagnostics: list[str] = []

        try:
            if device.backend == "cpu":
                memory = MemoryMonitor.snapshot()
                total = memory.total_bytes
                available = memory.available_bytes
                allocated = memory.process_rss_bytes
                reserved = None
            elif device.backend in {"cuda", "rocm"}:
                free, capacity = torch.cuda.mem_get_info(device.device_index or 0)
                total = int(capacity)
                available = int(free)
                allocated = int(torch.cuda.memory_allocated(device.device_index or 0))
                reserved = int(torch.cuda.memory_reserved(device.device_index or 0))
            elif device.backend == "xpu":
                memory_query = getattr(torch.xpu, "mem_get_info", None)
                if callable(memory_query):
                    free, capacity = memory_query(device.device_index or 0)
                    total = int(capacity)
                    available = int(free)
                allocated_query = getattr(torch.xpu, "memory_allocated", None)
                reserved_query = getattr(torch.xpu, "memory_reserved", None)
                if callable(allocated_query):
                    allocated = int(allocated_query(device.device_index or 0))
                if callable(reserved_query):
                    reserved = int(reserved_query(device.device_index or 0))
            elif device.backend == "mps":
                allocated_query = getattr(torch.mps, "current_allocated_memory", None)
                reserved_query = getattr(torch.mps, "driver_allocated_memory", None)
                if callable(allocated_query):
                    allocated = int(allocated_query())
                if callable(reserved_query):
                    reserved = int(reserved_query())
            else:
                diagnostics.append(f"No reliable memory-query API is known for {device.backend}.")
        except Exception as error:
            diagnostics.append(f"Device memory query failed: {type(error).__name__}: {error}")

        if device.vendor == "NVIDIA" and device.backend == "cuda":
            try:
                import pynvml

                pynvml.nvmlInit()
                handle = pynvml.nvmlDeviceGetHandleByIndex(device.device_index or 0)
                utilization = float(
                    pynvml.nvmlDeviceGetUtilizationRates(handle).gpu
                )
                temperature = float(
                    pynvml.nvmlDeviceGetTemperature(
                        handle,
                        pynvml.NVML_TEMPERATURE_GPU,
                    )
                )
            except ImportError:
                diagnostics.append("NVIDIA utilization/temperature unavailable: optional pynvml package is absent.")
            except Exception as error:
                diagnostics.append(
                    f"NVIDIA telemetry query failed: {type(error).__name__}: {error}"
                )
        else:
            diagnostics.append(
                f"Utilization and temperature are unavailable through a verified API for {device.backend}."
            )

        return DeviceMetrics(
            device_id=device.id,
            memory_total_bytes=total,
            memory_available_bytes=available,
            memory_allocated_bytes=allocated,
            memory_reserved_bytes=reserved,
            utilization_percent=utilization,
            temperature_celsius=temperature,
            diagnostics=tuple(diagnostics),
        )



@dataclass(frozen=True, slots=True)
class MultiDevicePlan:
    """Opt-in multi-device execution proposal; not proof of runtime support."""

    status: str
    backend: str | None
    strategy: str | None
    device_ids: tuple[str, ...]
    minimum_available_memory_bytes: int | None
    diagnostics: tuple[str, ...]


class MultiDevicePlanner:
    """Validate homogeneous multi-GPU candidates without launching workers."""

    @classmethod
    def plan(
        cls,
        devices: list[DeviceInfo],
        reports: list[CapabilityReport],
        *,
        enabled: bool = False,
        required_dtype: str = "fp32",
        require_sdpa: bool = True,
    ) -> MultiDevicePlan:
        if not enabled:
            return MultiDevicePlan(
                status="disabled",
                backend=None,
                strategy=None,
                device_ids=(),
                minimum_available_memory_bytes=None,
                diagnostics=("Multi-GPU execution is opt-in and is currently disabled.",),
            )

        reports_by_id = {report.device_id: report for report in reports}
        candidates = []
        diagnostics = []
        for device in devices:
            if device.kind == "cpu":
                continue
            eligible, reason = DeviceSelector._is_eligible(
                device,
                reports_by_id.get(device.id),
                required_dtype,
                require_sdpa,
            )
            if eligible:
                candidates.append(device)
            else:
                diagnostics.append(f"{device.id} excluded: {reason}")

        if len(candidates) < 2:
            return MultiDevicePlan(
                status="unavailable",
                backend=None,
                strategy=None,
                device_ids=tuple(device.id for device in candidates),
                minimum_available_memory_bytes=None,
                diagnostics=tuple((
                    *diagnostics,
                    "At least two accelerator devices must pass the same capability requirements.",
                )),
            )

        backends = {device.backend for device in candidates}
        vendors = {device.vendor for device in candidates}
        if len(backends) != 1 or len(vendors) != 1:
            return MultiDevicePlan(
                status="rejected",
                backend=None,
                strategy=None,
                device_ids=tuple(device.id for device in candidates),
                minimum_available_memory_bytes=None,
                diagnostics=tuple((
                    *diagnostics,
                    "Mixed-backend or mixed-vendor multi-GPU execution is not supported.",
                )),
            )

        backend = candidates[0].backend
        if backend not in {"cuda", "rocm"}:
            return MultiDevicePlan(
                status="unsupported",
                backend=backend,
                strategy=None,
                device_ids=tuple(device.id for device in candidates),
                minimum_available_memory_bytes=None,
                diagnostics=tuple((
                    *diagnostics,
                    f"No validated multi-device execution strategy is implemented for {backend}.",
                )),
            )

        available = [
            device.memory_available_bytes
            for device in candidates
            if device.memory_available_bytes is not None
        ]
        minimum_memory = min(available) if available else None
        diagnostics.append(
            "Candidate strategy: torch DistributedDataParallel, one process per accelerator."
        )
        diagnostics.append(
            "This is a planning result only; real-device launch and scaling are not implemented or validated."
        )
        if minimum_memory is None:
            diagnostics.append("Available memory is unknown for one or more candidate devices.")
        else:
            diagnostics.append(
                f"Memory-sensitive workloads should plan around the smallest reported free-memory value ({minimum_memory} bytes)."
            )

        return MultiDevicePlan(
            status="candidate",
            backend=backend,
            strategy="torch.distributed.DistributedDataParallel",
            device_ids=tuple(device.id for device in candidates),
            minimum_available_memory_bytes=minimum_memory,
            diagnostics=tuple(diagnostics),
        )
