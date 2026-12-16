from __future__ import annotations

import copy
import gc
import platform
import sys
import time
from pathlib import Path

import torch

from cavde.checkpoint import Checkpoint
from cavde.config import CONFIG
from cavde.factory import (
    apply_inference_precision,
    create_model,
    create_tokenizer_from_vocab,
    inspect_device_inventory,
    place_model,
    quantize_model,
    resolved_device_for,
)
from cavde.generation import GreedyGenerator
from cavde.memory import DeviceMonitor, DeviceSelector, MemoryMonitor
from cavde.vocabulary import Vocabulary


WARMUP_RUNS = 1
MEASURED_RUNS = 3


def _load_model(vocab_size: int):
    checkpoint = Checkpoint()
    state = None

    if checkpoint.has_last():
        try:
            with torch.device("meta"):
                model = create_model(vocab_size=vocab_size)
            state = checkpoint.load_last(model, mmap=True, assign=True)
        except Exception as error:
            print(f"mmap load fallback: {error}")
            model = create_model(vocab_size=vocab_size)
            state = checkpoint.load_last(model, mmap=False)
    else:
        model = create_model(vocab_size=vocab_size)

    return model.eval(), state


def _format_bytes(value: int | None) -> str:
    if value is None:
        return "unavailable"
    return f"{value / (1024 * 1024):.2f} MiB"


def _benchmark_candidates(devices, reports):
    reports_by_id = {report.device_id: report for report in reports}
    requested = CONFIG.device.lower()

    if requested not in {"auto", "automatic"}:
        selection = DeviceSelector.select(
            devices,
            reports,
            requested_device=CONFIG.device,
            required_dtype="fp32",
            require_sdpa=CONFIG.use_sdpa,
            allow_cpu_fallback=CONFIG.allow_cpu_fallback,
        )
        if not selection.success:
            raise RuntimeError("\n".join(selection.diagnostics))
        candidates = [selection.selected_device]
    else:
        candidates = []
        for device in devices:
            report = reports_by_id.get(device.id)
            eligible, _ = DeviceSelector._is_eligible(
                device,
                report,
                required_dtype="fp32",
                require_sdpa=CONFIG.use_sdpa,
            )
            if eligible:
                candidates.append(device)

    if CONFIG.inference_quantization.lower() == "int8":
        if requested not in {"auto", "automatic"} and any(
            device.backend != "cpu" for device in candidates
        ):
            raise RuntimeError("Dynamic INT8 inference quantization is CPU-only; select CPU explicitly.")
        candidates = [device for device in candidates if device.backend == "cpu"]

    if not candidates:
        raise RuntimeError("No device passed the benchmark's required capability checks.")

    return candidates, reports_by_id


def benchmark():
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

    startup = MemoryMonitor.snapshot()
    vocab_path = Path("checkpoints/vocab.json")
    if not vocab_path.exists():
        print("Vocabulary not found:", vocab_path)
        return

    vocab = Vocabulary()
    vocab.load(vocab_path)
    tokenizer = create_tokenizer_from_vocab(vocab)
    base_model, state = _load_model(len(vocab))
    parameter_count = sum(parameter.numel() for parameter in base_model.parameters())
    checkpoint_epoch = state.get("epoch") if state else None
    checkpoint_loss = state.get("loss") if state else None
    del state

    devices, reports = inspect_device_inventory()
    candidates, reports_by_id = _benchmark_candidates(devices, reports)

    print()
    print("=" * 58)
    print("             CAVDE UGS MULTI-DEVICE BENCHMARK")
    print("=" * 58)
    print("Checkpoint epoch :", checkpoint_epoch)
    print("Checkpoint loss  :", checkpoint_loss)
    print("Model source     :", "trained checkpoint" if checkpoint_epoch is not None else "random untrained initialization (no last.pt)")
    print("Parameters       :", f"{parameter_count:,}")
    print("Model config     :", f"d_model={CONFIG.d_model}, layers={CONFIG.num_layers}, "
          f"heads={CONFIG.num_heads}, max_seq={CONFIG.max_sequence_length}")
    print("PyTorch          :", torch.__version__)
    print("Python           :", platform.python_version())
    print("Platform         :", platform.platform())
    print("Warm-up runs     :", WARMUP_RUNS)
    print("Measured runs    :", MEASURED_RUNS)
    print("Workload         : prompt='halo', max_new_tokens=32, top_k=1")
    print("Same checkpoint/model weights are copied to each tested device.")
    print()

    successful = 0
    for info in candidates:
        report = reports_by_id[info.id]
        runtime_device = resolved_device_for(info, report)
        candidate_model = None
        try:
            candidate_model = copy.deepcopy(base_model)
            quantization = CONFIG.inference_quantization.lower()
            if quantization not in {"none", "fp32"}:
                candidate_model = quantize_model(candidate_model, quantization)
                precision = "quantized"
                precision_warning = None
            else:
                precision, precision_warning = runtime_device.resolve_precision(
                    CONFIG.inference_precision
                )
                candidate_model = apply_inference_precision(candidate_model, precision)

            candidate_model = place_model(candidate_model, runtime_device)
            candidate_model.eval()
            model_bytes = MemoryMonitor.model_storage_bytes(candidate_model)
            generator = GreedyGenerator(
                candidate_model,
                tokenizer,
                max_new_tokens=32,
                top_k=1,
            )
            before = DeviceMonitor.snapshot(info)

            for _ in range(WARMUP_RUNS):
                generator.generate("halo")
            DeviceMonitor.synchronize(info)

            latencies = []
            generated_tokens = 0
            response = ""
            for _ in range(MEASURED_RUNS):
                DeviceMonitor.synchronize(info)
                started = time.perf_counter()
                response = generator.generate("halo")
                DeviceMonitor.synchronize(info)
                latencies.append((time.perf_counter() - started) * 1000)
                generated_tokens += len(tokenizer.encode(response))

            after = DeviceMonitor.snapshot(info)
            system_after = MemoryMonitor.snapshot()
            total_seconds = sum(latencies) / 1000
            average_latency = sum(latencies) / len(latencies)
            tokens_per_second = (
                generated_tokens / total_seconds
                if total_seconds > 0
                else 0.0
            )

            print(f"--- {info.name} [{info.backend}] ---")
            print("Device ID          :", info.id)
            print("Precision          :", precision)
            if precision_warning:
                print("Precision warning  :", precision_warning)
            print("Quantization       :", CONFIG.inference_quantization)
            print("Parameters         :", f"{parameter_count:,}")
            print("Model storage      :", _format_bytes(model_bytes))
            print("Average latency    :", f"{average_latency:.2f} ms")
            print("Generated tokens   :", generated_tokens)
            print("Throughput         :", f"{tokens_per_second:.2f} tokens/s")
            print("Device memory total:", _format_bytes(after.memory_total_bytes))
            print("Device memory free :", _format_bytes(after.memory_available_bytes))
            print("Memory allocated before:", _format_bytes(before.memory_allocated_bytes))
            print("Memory allocated after :", _format_bytes(after.memory_allocated_bytes))
            print("Memory reserved    :", _format_bytes(after.memory_reserved_bytes))
            print("Device utilization :", (
                f"{after.utilization_percent:.1f}%"
                if after.utilization_percent is not None
                else "unavailable"
            ))
            print("Device temperature :", (
                f"{after.temperature_celsius:.1f} C"
                if after.temperature_celsius is not None
                else "unavailable"
            ))
            print("System RAM free    :", _format_bytes(system_after.available_bytes))
            print("Process RSS current:", _format_bytes(system_after.process_rss_bytes))
            print("Process RSS peak   :", _format_bytes(system_after.process_peak_rss_bytes))
            print("Process RSS start  :", _format_bytes(startup.process_rss_bytes))
            print("Response sample    :", response)
            for diagnostic in after.diagnostics:
                print("Metric note        :", diagnostic)
            print()
            successful += 1
        except Exception as error:
            print(f"--- {info.name} [{info.backend}] FAILED ---")
            print(f"Benchmark error: {type(error).__name__}: {error}")
            print("Other device benchmarks will continue.")
            print()
        finally:
            del candidate_model
            gc.collect()

    del base_model
    gc.collect()
    print(f"Benchmark summary: {successful}/{len(candidates)} device runs completed.")
