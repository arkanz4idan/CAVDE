import unittest

from cavde.data.validator import DatasetValidator
from cavde.memory import MemoryMonitor


class TestDatasetValidator(unittest.TestCase):
    def test_separates_valid_and_invalid_samples(self):
        samples = [
            {"input": "hello", "output": "world"},
            {"input": "", "output": "missing input"},
            {"input": "question", "output": "answer"},
        ]
        valid, errors = DatasetValidator().validate(samples)
        self.assertEqual(len(valid), 2)
        self.assertEqual(len(errors), 1)



class TestMemoryMonitor(unittest.TestCase):
    def test_snapshot_has_process_memory(self):
        snapshot = MemoryMonitor.snapshot()
        self.assertIsNotNone(snapshot.process_rss_bytes)
        self.assertGreater(snapshot.process_rss_bytes, 0)
        if snapshot.total_bytes is not None:
            self.assertGreater(snapshot.total_bytes, 0)
            self.assertGreaterEqual(snapshot.available_bytes, 0)



class TestDeviceDiscovery(unittest.TestCase):
    def test_cpu_is_always_present_when_optional_runtimes_are_missing(self):
        from unittest.mock import patch

        from cavde.memory import DeviceDiscovery

        with (
            patch.object(DeviceDiscovery, "_discover_hardware", return_value=([], ())),
            patch.object(DeviceDiscovery, "_discover_framework_devices", return_value=([], ())),
            patch.object(DeviceDiscovery, "_discover_vulkan_devices", return_value=([], ())),
        ):
            devices = DeviceDiscovery.discover()

        self.assertEqual(len(devices), 1)
        self.assertEqual(devices[0].backend, "cpu")
        self.assertEqual(devices[0].runtime_status, "runtime_available")
        self.assertEqual(devices[0].execution_status, "not_tested")

    def test_multiple_physical_gpus_are_kept_as_separate_records(self):
        from unittest.mock import patch

        from cavde.memory import DeviceDiscovery

        hardware = [
            {
                "name": "Adapter Alpha",
                "vendor": "OtherVendor",
                "device_index": 0,
                "memory_total_bytes": None,
            },
            {
                "name": "Adapter Beta",
                "vendor": "OtherVendor",
                "device_index": 1,
                "memory_total_bytes": None,
            },
        ]
        with (
            patch.object(DeviceDiscovery, "_discover_hardware", return_value=(hardware, ())),
            patch.object(DeviceDiscovery, "_discover_framework_devices", return_value=([], ())),
            patch.object(DeviceDiscovery, "_discover_vulkan_devices", return_value=([], ())),
        ):
            devices = DeviceDiscovery.discover()

        accelerators = [device for device in devices if device.kind == "accelerator"]
        self.assertEqual(
            {device.name for device in accelerators},
            {"Adapter Alpha", "Adapter Beta"},
        )
        self.assertEqual(
            len(accelerators),
            2 * len(DeviceDiscovery.BACKENDS),
        )
        self.assertEqual(len({device.id for device in accelerators}), len(accelerators))
        self.assertTrue(any(device.id == "gpu0:cuda" for device in accelerators))
        self.assertTrue(any(device.id == "gpu1:cuda" for device in accelerators))

    def test_intel_gpu_is_not_marked_executable_without_xpu_runtime(self):
        from unittest.mock import patch

        from cavde.memory import DeviceDiscovery

        hardware = [
            {
                "name": "Intel UHD Test Adapter",
                "vendor": "Intel",
                "device_index": 0,
                "memory_total_bytes": None,
            }
        ]
        with (
            patch.object(DeviceDiscovery, "_discover_hardware", return_value=(hardware, ())),
            patch.object(DeviceDiscovery, "_discover_framework_devices", return_value=([], ())),
            patch.object(
                DeviceDiscovery,
                "_discover_vulkan_devices",
                return_value=(["Intel UHD Test Adapter"], ()),
            ),
        ):
            devices = DeviceDiscovery.discover()

        xpu = next(device for device in devices if device.backend == "xpu")
        vulkan = next(device for device in devices if device.backend == "vulkan")
        self.assertEqual(xpu.runtime_status, "not_detected")
        self.assertEqual(xpu.execution_status, "detected_only")
        self.assertEqual(vulkan.runtime_status, "detected_only")
        self.assertEqual(vulkan.execution_status, "detected_only")
        mps = next(device for device in devices if device.backend == "mps")
        self.assertEqual(mps.runtime_status, "unsupported")
        self.assertEqual(mps.execution_status, "unsupported")

    def test_framework_device_is_reported_when_os_name_cannot_be_matched(self):
        from unittest.mock import patch

        from cavde.memory import DeviceDiscovery

        hardware = [
            {
                "name": "NVIDIA Adapter",
                "vendor": "NVIDIA",
                "device_index": 0,
                "memory_total_bytes": 1024,
            }
        ]
        framework = [
            {
                "backend": "cuda",
                "index": 0,
                "name": "NVIDIA Adapter",
                "vendor": "NVIDIA",
                "memory_total_bytes": 2048,
                "memory_available_bytes": 1024,
            }
        ]
        with (
            patch.object(DeviceDiscovery, "_discover_hardware", return_value=(hardware, ())),
            patch.object(DeviceDiscovery, "_discover_framework_devices", return_value=(framework, ())),
            patch.object(DeviceDiscovery, "_discover_vulkan_devices", return_value=([], ())),
        ):
            devices = DeviceDiscovery.discover()

        cuda = next(device for device in devices if device.backend == "cuda")
        self.assertEqual(cuda.runtime_status, "runtime_available")
        self.assertEqual(cuda.execution_status, "not_tested")
        self.assertEqual(cuda.memory_total_bytes, 2048)



class TestDeviceDiscoveryDiagnostics(unittest.TestCase):
    def test_discovery_errors_remain_visible_on_cpu_record(self):
        from unittest.mock import patch
        from cavde.memory import DeviceDiscovery

        with (
            patch.object(DeviceDiscovery, "_discover_hardware", return_value=([], ("OS GPU scan unavailable",))),
            patch.object(DeviceDiscovery, "_discover_framework_devices", return_value=([], ("PyTorch runtime missing",))),
            patch.object(DeviceDiscovery, "_discover_vulkan_devices", return_value=([], ("vulkaninfo missing",))),
        ):
            cpu = DeviceDiscovery.discover()[0]

        self.assertEqual(cpu.backend, "cpu")
        self.assertIn("OS GPU scan unavailable", cpu.diagnostics)
        self.assertIn("PyTorch runtime missing", cpu.diagnostics)
        self.assertIn("vulkaninfo missing", cpu.diagnostics)

    def test_pci_vendor_ids_are_normalized(self):
        from cavde.memory import DeviceDiscovery

        self.assertEqual(DeviceDiscovery._vendor_from_pci_id(r"PCI\VEN_8086&DEV_A780"), "Intel")
        self.assertEqual(DeviceDiscovery._vendor_from_pci_id("0x10DE"), "NVIDIA")
        self.assertEqual(DeviceDiscovery._vendor_from_pci_id("0x1002"), "AMD")
        self.assertIsNone(DeviceDiscovery._vendor_from_pci_id("0xFFFF"))

    def test_backend_platform_and_vendor_compatibility_is_explicit(self):
        from unittest.mock import patch
        from cavde.memory import DeviceDiscovery

        with patch("sys.platform", "win32"):
            self.assertTrue(DeviceDiscovery._backend_compatibility("cuda", "NVIDIA")[0])
            self.assertFalse(DeviceDiscovery._backend_compatibility("rocm", "AMD")[0])
            self.assertFalse(DeviceDiscovery._backend_compatibility("mps", "Apple")[0])
            self.assertTrue(DeviceDiscovery._backend_compatibility("directml", "Intel")[0])
        with patch("sys.platform", "linux"):
            self.assertTrue(DeviceDiscovery._backend_compatibility("rocm", "AMD")[0])
            self.assertFalse(DeviceDiscovery._backend_compatibility("directml", "NVIDIA")[0])
            self.assertTrue(DeviceDiscovery._backend_compatibility("vulkan", "Intel")[0])



class TestDeviceCapabilityProbe(unittest.TestCase):
    def _cpu(self):
        from cavde.memory import DeviceInfo

        return DeviceInfo(
            id="cpu:0",
            kind="cpu",
            name="Test CPU",
            vendor="Test",
            backend="cpu",
            device_index=0,
            hardware_status="detected",
            runtime_status="runtime_available",
            execution_status="not_tested",
        )

    def test_cpu_passes_bounded_cavde_operation_probes(self):
        from cavde.memory import DeviceCapabilityProbe

        report = DeviceCapabilityProbe.probe(self._cpu())

        self.assertEqual(report.status, "probe_passed")
        self.assertIn("fp32", report.supported_dtypes)
        self.assertIn("matrix_multiplication", {
            name for name, state, _ in report.operation_results if state == "passed"
        })
        self.assertIn("attention_manual", {
            name for name, state, _ in report.operation_results if state == "passed"
        })
        self.assertIn("attention_sdpa", {
            name for name, state, _ in report.operation_results if state == "passed"
        })

    def test_detection_only_gpu_is_not_probed_or_marked_usable(self):
        from cavde.memory import DeviceCapabilityProbe, DeviceInfo

        gpu = DeviceInfo(
            id="gpu0:vulkan",
            kind="accelerator",
            name="Detected GPU",
            vendor="Intel",
            backend="vulkan",
            device_index=0,
            hardware_status="detected",
            runtime_status="detected_only",
            execution_status="detected_only",
            diagnostics=("No execution adapter is registered.",),
        )
        report = DeviceCapabilityProbe.probe(gpu)

        self.assertEqual(report.status, "unusable")
        self.assertFalse(report.usable)
        self.assertTrue(all(state == "not_tested" for _, state, _ in report.operation_results))

    def test_runtime_without_a_known_adapter_fails_safely(self):
        from cavde.memory import DeviceCapabilityProbe, DeviceInfo

        candidate = DeviceInfo(
            id="gpu0:unknown",
            kind="accelerator",
            name="Unknown accelerator",
            vendor="Unknown",
            backend="unknown",
            device_index=0,
            hardware_status="detected",
            runtime_status="runtime_available",
            execution_status="not_tested",
        )
        report = DeviceCapabilityProbe.probe(candidate)

        self.assertEqual(report.status, "failed")
        self.assertIn("No executable PyTorch adapter", report.diagnostics[0])


    def test_failed_accelerator_probe_does_not_break_cpu_tensor_operations(self):
        from unittest.mock import patch
        import torch
        from cavde.memory import DeviceCapabilityProbe, DeviceInfo

        candidate = DeviceInfo(
            id="gpu0:cuda",
            kind="accelerator",
            name="Mock NVIDIA GPU",
            vendor="NVIDIA",
            backend="cuda",
            device_index=0,
            hardware_status="detected",
            runtime_status="runtime_available",
            execution_status="not_tested",
        )
        with patch("torch.ones", side_effect=RuntimeError("simulated allocation failure")):
            report = DeviceCapabilityProbe.probe(candidate)

        self.assertEqual(report.status, "failed")
        self.assertTrue(torch.ones((2, 2), device="cpu").isfinite().all().item())



class TestDeviceSelector(unittest.TestCase):
    def _device(self, device_id, backend, kind="accelerator", available=None):
        from cavde.memory import DeviceInfo

        return DeviceInfo(
            id=device_id,
            kind=kind,
            name=device_id,
            vendor="Test",
            backend=backend,
            device_index=0,
            hardware_status="detected",
            runtime_status="runtime_available",
            execution_status="not_tested",
            memory_total_bytes=16_000_000_000 if kind != "cpu" else 8_000_000_000,
            memory_available_bytes=available,
        )

    def _report(self, device_id, status="probe_passed", dtypes=("fp32", "fp16", "bf16")):
        from cavde.memory import CapabilityReport

        return CapabilityReport(
            device_id=device_id,
            backend=device_id.split(":")[-1],
            status=status,
            supported_dtypes=dtypes,
            operation_results=(
                ("allocation_transfer", "passed", None),
                ("synchronization", "passed", None),
                ("matrix_multiplication", "passed", None),
                ("attention_manual", "passed", None),
                ("attention_sdpa", "passed", None),
            ),
            memory_query_available=True,
            diagnostics=(),
        )

    def test_auto_selection_prefers_eligible_accelerator(self):
        from cavde.memory import DeviceSelector

        cpu = self._device("cpu:0", "cpu", kind="cpu", available=2_000_000_000)
        gpu = self._device("gpu0:cuda", "cuda", available=6_000_000_000)
        result = DeviceSelector.select(
            [cpu, gpu],
            [self._report(cpu.id), self._report(gpu.id)],
        )

        self.assertTrue(result.success)
        self.assertEqual(result.selected_device.id, "gpu0:cuda")
        self.assertFalse(result.fallback_used)

    def test_auto_selection_uses_cpu_fallback_when_no_accelerator_passes(self):
        from cavde.memory import DeviceSelector

        cpu = self._device("cpu:0", "cpu", kind="cpu", available=2_000_000_000)
        gpu = self._device("gpu0:xpu", "xpu", available=None)
        failed_gpu = self._report(gpu.id, status="failed", dtypes=())
        result = DeviceSelector.select(
            [cpu, gpu],
            [self._report(cpu.id), failed_gpu],
        )

        self.assertEqual(result.selected_device.id, "cpu:0")
        self.assertTrue(result.fallback_used)
        self.assertTrue(any("gpu0:xpu rejected" in item for item in result.diagnostics))

    def test_manual_selection_never_falls_back(self):
        from cavde.memory import DeviceSelector

        cpu = self._device("cpu:0", "cpu", kind="cpu", available=2_000_000_000)
        gpu = self._device("gpu0:cuda", "cuda", available=None)
        result = DeviceSelector.select(
            [cpu, gpu],
            [self._report(cpu.id), self._report(gpu.id, status="failed", dtypes=())],
            requested_device="gpu0:cuda",
        )

        self.assertFalse(result.success)
        self.assertIsNone(result.selected_device)
        self.assertFalse(result.fallback_used)
        self.assertIn("rejected", result.diagnostics[0])

    def test_manual_backend_request_rejects_ambiguous_multiple_devices(self):
        from cavde.memory import DeviceSelector

        first = self._device("gpu0:cuda", "cuda", available=4_000_000_000)
        second = self._device("gpu1:cuda", "cuda", available=8_000_000_000)
        result = DeviceSelector.select(
            [first, second],
            [self._report(first.id), self._report(second.id)],
            requested_device="cuda",
        )

        self.assertFalse(result.success)
        self.assertIn("ambiguous", result.diagnostics[0])


    def test_cpu_fallback_can_be_disabled(self):
        from cavde.memory import DeviceSelector

        cpu = self._device("cpu:0", "cpu", kind="cpu", available=2_000_000_000)
        result = DeviceSelector.select(
            [cpu],
            [self._report(cpu.id)],
            allow_cpu_fallback=False,
        )

        self.assertFalse(result.success)
        self.assertIsNone(result.selected_device)
        self.assertFalse(result.fallback_used)

    def test_auto_selection_respects_required_precision_and_sdpa(self):
        from cavde.memory import DeviceSelector

        cpu = self._device("cpu:0", "cpu", kind="cpu", available=2_000_000_000)
        report = self._report(cpu.id, dtypes=("fp32",))
        result = DeviceSelector.select(
            [cpu],
            [report],
            required_dtype="bf16",
            require_sdpa=True,
        )

        self.assertFalse(result.success)
        self.assertTrue(any("Required precision bf16" in item for item in result.diagnostics))



class TestRuntimeDeviceResolution(unittest.TestCase):
    def test_manual_cpu_resolution_returns_verified_runtime(self):
        from cavde.factory import resolve_device

        resolved = resolve_device("cpu:0")

        self.assertEqual(resolved.info.backend, "cpu")
        self.assertEqual(resolved.torch_device.type, "cpu")
        self.assertEqual(resolved.capability.status, "probe_passed")
        self.assertIn("fp32", resolved.capability.supported_dtypes)

    def test_unknown_manual_device_fails_without_fallback(self):
        from cavde.factory import resolve_device

        with self.assertRaisesRegex(RuntimeError, "could not resolve a usable device"):
            resolve_device("not-a-real-device")

    def test_unverified_precision_falls_back_to_verified_fp32(self):
        from cavde.factory import resolve_device

        resolved = resolve_device("cpu")
        precision, warning = resolved.resolve_precision("fp64")

        self.assertEqual(precision, "fp32")
        self.assertIsNotNone(warning)




class TestDeviceMonitor(unittest.TestCase):
    def test_cpu_memory_metrics_are_reported_and_telemetry_stays_unavailable(self):
        from cavde.memory import DeviceInfo, DeviceMonitor

        cpu = DeviceInfo(
            id="cpu:0",
            kind="cpu",
            name="Test CPU",
            vendor="Windows",
            backend="cpu",
            device_index=0,
            hardware_status="detected",
            runtime_status="runtime_available",
            execution_status="probe_passed",
        )
        metrics = DeviceMonitor.snapshot(cpu)

        self.assertEqual(metrics.device_id, "cpu:0")
        self.assertIsNotNone(metrics.memory_total_bytes)
        self.assertIsNotNone(metrics.memory_available_bytes)
        self.assertIsNone(metrics.utilization_percent)
        self.assertIsNone(metrics.temperature_celsius)
        self.assertIsNone(metrics.memory_reserved_bytes)

    def test_cpu_synchronization_is_a_safe_no_op(self):
        from cavde.memory import DeviceInfo, DeviceMonitor

        cpu = DeviceInfo(
            id="cpu:0",
            kind="cpu",
            name="Test CPU",
            vendor="Windows",
            backend="cpu",
            device_index=0,
            hardware_status="detected",
            runtime_status="runtime_available",
            execution_status="probe_passed",
        )
        DeviceMonitor.synchronize(cpu)



class TestDeviceTelemetry(unittest.TestCase):
    def test_cuda_memory_metrics_are_reported_without_fabricating_telemetry(self):
        from unittest.mock import patch
        from cavde.memory import DeviceInfo, DeviceMonitor

        cuda = DeviceInfo(
            id="gpu0:cuda",
            kind="accelerator",
            name="Mock NVIDIA GPU",
            vendor="NVIDIA",
            backend="cuda",
            device_index=0,
            hardware_status="detected",
            runtime_status="runtime_available",
            execution_status="probe_passed",
        )
        with (
            patch("torch.cuda.mem_get_info", return_value=(1024, 4096)),
            patch("torch.cuda.memory_allocated", return_value=512),
            patch("torch.cuda.memory_reserved", return_value=768),
        ):
            metrics = DeviceMonitor.snapshot(cuda)

        self.assertEqual(metrics.memory_total_bytes, 4096)
        self.assertEqual(metrics.memory_available_bytes, 1024)
        self.assertEqual(metrics.memory_allocated_bytes, 512)
        self.assertEqual(metrics.memory_reserved_bytes, 768)
        self.assertTrue(
            metrics.utilization_percent is None
            or 0 <= metrics.utilization_percent <= 100
        )



class TestBenchmarkCandidateSelection(unittest.TestCase):
    def _device(self, device_id, backend, kind="accelerator"):
        from cavde.memory import DeviceInfo

        return DeviceInfo(
            id=device_id,
            kind=kind,
            name=device_id,
            vendor="Test",
            backend=backend,
            device_index=0,
            hardware_status="detected",
            runtime_status="runtime_available",
            execution_status="not_tested",
            memory_total_bytes=4096,
            memory_available_bytes=2048,
        )

    def _report(self, device_id):
        from cavde.memory import CapabilityReport

        return CapabilityReport(
            device_id=device_id,
            backend=device_id.split(":")[-1],
            status="probe_passed",
            supported_dtypes=("fp32", "fp16", "bf16"),
            operation_results=(
                ("allocation_transfer", "passed", None),
                ("synchronization", "passed", None),
                ("matrix_multiplication", "passed", None),
                ("attention_manual", "passed", None),
                ("attention_sdpa", "passed", None),
            ),
            memory_query_available=True,
            diagnostics=(),
        )

    def test_auto_benchmark_includes_every_eligible_device(self):
        from cavde.config import CONFIG
        from benchmark import _benchmark_candidates

        previous = (CONFIG.device, CONFIG.inference_quantization, CONFIG.use_sdpa)
        try:
            CONFIG.device = "auto"
            CONFIG.inference_quantization = "none"
            CONFIG.use_sdpa = True
            cpu = self._device("cpu:0", "cpu", kind="cpu")
            gpu = self._device("gpu0:cuda", "cuda")
            candidates, _ = _benchmark_candidates(
                [cpu, gpu],
                [self._report(cpu.id), self._report(gpu.id)],
            )
            self.assertEqual({device.id for device in candidates}, {cpu.id, gpu.id})
        finally:
            CONFIG.device, CONFIG.inference_quantization, CONFIG.use_sdpa = previous

    def test_auto_int8_benchmark_is_cpu_only(self):
        from cavde.config import CONFIG
        from benchmark import _benchmark_candidates

        previous = (CONFIG.device, CONFIG.inference_quantization, CONFIG.use_sdpa)
        try:
            CONFIG.device = "auto"
            CONFIG.inference_quantization = "int8"
            CONFIG.use_sdpa = True
            cpu = self._device("cpu:0", "cpu", kind="cpu")
            gpu = self._device("gpu0:cuda", "cuda")
            candidates, _ = _benchmark_candidates(
                [cpu, gpu],
                [self._report(cpu.id), self._report(gpu.id)],
            )
            self.assertEqual([device.id for device in candidates], [cpu.id])
        finally:
            CONFIG.device, CONFIG.inference_quantization, CONFIG.use_sdpa = previous

    def test_manual_benchmark_does_not_silently_fallback(self):
        from cavde.config import CONFIG
        from benchmark import _benchmark_candidates

        previous = (CONFIG.device, CONFIG.inference_quantization, CONFIG.use_sdpa)
        try:
            CONFIG.device = "gpu0:cuda"
            CONFIG.inference_quantization = "none"
            CONFIG.use_sdpa = True
            cpu = self._device("cpu:0", "cpu", kind="cpu")
            with self.assertRaisesRegex(RuntimeError, "not found"):
                _benchmark_candidates([cpu], [self._report(cpu.id)])
        finally:
            CONFIG.device, CONFIG.inference_quantization, CONFIG.use_sdpa = previous



class TestMultiDevicePlanner(unittest.TestCase):
    def _device(self, device_id, backend="cuda", vendor="NVIDIA", available=4096):
        from cavde.memory import DeviceInfo

        return DeviceInfo(
            id=device_id,
            kind="accelerator",
            name=device_id,
            vendor=vendor,
            backend=backend,
            device_index=int(device_id.split(":")[0].replace("gpu", "")),
            hardware_status="detected",
            runtime_status="runtime_available",
            execution_status="not_tested",
            memory_total_bytes=8192,
            memory_available_bytes=available,
        )

    def _report(self, device_id, backend="cuda"):
        from cavde.memory import CapabilityReport

        return CapabilityReport(
            device_id=device_id,
            backend=backend,
            status="probe_passed",
            supported_dtypes=("fp32", "fp16", "bf16"),
            operation_results=(
                ("allocation_transfer", "passed", None),
                ("synchronization", "passed", None),
                ("matrix_multiplication", "passed", None),
                ("attention_manual", "passed", None),
                ("attention_sdpa", "passed", None),
            ),
            memory_query_available=True,
            diagnostics=(),
        )

    def test_multi_gpu_is_disabled_by_default(self):
        from cavde.memory import MultiDevicePlanner

        result = MultiDevicePlanner.plan([], [], enabled=False)
        self.assertEqual(result.status, "disabled")
        self.assertEqual(result.device_ids, ())

    def test_requires_two_compatible_accelerators(self):
        from cavde.memory import MultiDevicePlanner

        gpu = self._device("gpu0:cuda")
        result = MultiDevicePlanner.plan(
            [gpu],
            [self._report(gpu.id)],
            enabled=True,
        )
        self.assertEqual(result.status, "unavailable")

    def test_homogeneous_cuda_candidates_produce_ddp_plan_and_memory_floor(self):
        from cavde.memory import MultiDevicePlanner

        first = self._device("gpu0:cuda", available=3500)
        second = self._device("gpu1:cuda", available=2100)
        result = MultiDevicePlanner.plan(
            [first, second],
            [self._report(first.id), self._report(second.id)],
            enabled=True,
        )

        self.assertEqual(result.status, "candidate")
        self.assertEqual(result.backend, "cuda")
        self.assertEqual(result.strategy, "torch.distributed.DistributedDataParallel")
        self.assertEqual(result.minimum_available_memory_bytes, 2100)
        self.assertEqual(set(result.device_ids), {first.id, second.id})

    def test_mixed_vendor_candidates_are_rejected(self):
        from cavde.memory import MultiDevicePlanner

        nvidia = self._device("gpu0:cuda", vendor="NVIDIA")
        amd = self._device("gpu1:cuda", vendor="AMD")
        result = MultiDevicePlanner.plan(
            [nvidia, amd],
            [self._report(nvidia.id), self._report(amd.id)],
            enabled=True,
        )
        self.assertEqual(result.status, "rejected")
        self.assertTrue(any("Mixed-backend or mixed-vendor" in item for item in result.diagnostics))

    def test_unvalidated_backend_has_no_execution_strategy(self):
        from cavde.memory import MultiDevicePlanner

        first = self._device("gpu0:xpu", backend="xpu", vendor="Intel")
        second = self._device("gpu1:xpu", backend="xpu", vendor="Intel")
        result = MultiDevicePlanner.plan(
            [first, second],
            [self._report(first.id, "xpu"), self._report(second.id, "xpu")],
            enabled=True,
        )
        self.assertEqual(result.status, "unsupported")
        self.assertIsNone(result.strategy)

if __name__ == '__main__':
    unittest.main()
