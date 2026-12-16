from __future__ import annotations

from pathlib import Path

import torch

from cavde.config import CONFIG
from cavde.losses import create_loss
from cavde.nn.brain import CAVDEModel
from cavde.tokenizers.simple import SimpleTokenizer
from cavde.vocabulary import Vocabulary
from cavde.scheduler import create_scheduler
from torch.utils.data import DataLoader
from cavde.data.collate import ConversationCollator


def create_tokenizer_from_vocab(
    vocab: Vocabulary,
) -> SimpleTokenizer:
    """
    Create tokenizer from an existing vocabulary.
    Used for inference/chat.
    """

    return SimpleTokenizer(vocab)

def create_collator():

    return ConversationCollator(
        pad_id=0,
    )
def create_dataloader(
    dataset,
    batch_size=32,
    shuffle=True,
    num_workers=None,
    prefetch_factor=None,
):
    workers = CONFIG.dataloader_workers if num_workers is None else num_workers
    prefetch = (
        CONFIG.dataloader_prefetch_factor
        if prefetch_factor is None
        else prefetch_factor
    )

    loader_options = {
        "dataset": dataset,
        "batch_size": batch_size,
        "shuffle": shuffle,
        "collate_fn": create_collator(),
        "num_workers": workers,
        "pin_memory": CONFIG.pin_memory and torch.cuda.is_available(),
    }

    if workers > 0:
        loader_options["prefetch_factor"] = prefetch
        loader_options["persistent_workers"] = True

    return DataLoader(**loader_options)

def create_tokenizer(dataset_path: str | Path = "datasets/chat.txt") -> SimpleTokenizer:
    """
    Build vocabulary from dataset and create tokenizer.
    """

    vocab = Vocabulary()

    dataset_path = Path(dataset_path)

    if dataset_path.exists():

        with open(dataset_path, "r", encoding="utf-8") as file:

            for line in file:

                line = line.strip()

                if not line:
                    continue

                if "|" not in line:
                    continue

                question, answer = line.split("|", 1)

                vocab.add_text(question)

                vocab.add_text(answer)

    vocab.build()

    return SimpleTokenizer(vocab)


def create_model(vocab_size: int) -> CAVDEModel:

    return CAVDEModel(
        vocab_size=vocab_size,
        d_model=CONFIG.d_model,
        layers=CONFIG.num_layers,
        heads=CONFIG.num_heads,
        feed_forward=CONFIG.feed_forward,
        dropout=CONFIG.dropout,
        max_length=CONFIG.max_sequence_length,
        use_sdpa=CONFIG.use_sdpa,
        causal_attention=CONFIG.causal_attention,
        activation_checkpointing=CONFIG.activation_checkpointing,
    )


def create_optimizer(model):
    optimizer_type = CONFIG.optimizer_type.lower()

    if optimizer_type == "adamw":
        return torch.optim.AdamW(
            model.parameters(),
            lr=CONFIG.learning_rate,
            weight_decay=CONFIG.weight_decay,
        )

    if optimizer_type == "adafactor":
        if not hasattr(torch.optim, "Adafactor"):
            raise RuntimeError("This PyTorch build does not provide Adafactor.")
        return torch.optim.Adafactor(
            model.parameters(),
            lr=CONFIG.learning_rate,
            weight_decay=CONFIG.weight_decay,
        )

    raise ValueError(f"Unsupported optimizer: {CONFIG.optimizer_type}")


def apply_inference_precision(model, precision: str = "fp32"):
    precision = precision.lower()
    dtype_map = {
        "fp32": torch.float32,
        "fp16": torch.float16,
        "bf16": torch.bfloat16,
    }
    if precision not in dtype_map:
        raise ValueError(f"Unsupported inference precision: {precision}")
    return model.to(dtype=dtype_map[precision])


def quantize_model(model, mode: str = "int8"):
    mode = mode.lower()

    if mode in {"none", "fp32"}:
        return model

    if mode == "int8":
        if next(model.parameters()).device.type != "cpu":
            raise ValueError("Dynamic INT8 quantization currently requires a CPU model.")
        return torch.ao.quantization.quantize_dynamic(
            model,
            {torch.nn.Linear},
            dtype=torch.qint8,
            inplace=False,
        )

    if mode == "int4":
        try:
            from torchao.quantization import Int4WeightOnlyConfig, quantize_
        except ImportError as exc:
            raise RuntimeError(
                "INT4 requires the optional torchao package; it is not installed."
            ) from exc

        quantize_(model, Int4WeightOnlyConfig())
        return model

    raise ValueError(f"Unsupported quantization mode: {mode}")


def create_loss_function():

    return create_loss(
        pad_id=0,
    )

def create_scheduler_instance(
    optimizer,
):

    return create_scheduler(
        optimizer,
        scheduler_type=CONFIG.scheduler,
        step_size=CONFIG.step_size,
        gamma=CONFIG.gamma,
        t_max=CONFIG.t_max,
    )



from dataclasses import dataclass

from cavde.memory import (
    CapabilityReport,
    DeviceCapabilityProbe,
    DeviceDiscovery,
    DeviceInfo,
    DeviceSelection,
    DeviceSelector,
)


@dataclass(frozen=True)
class ResolvedDevice:
    """One selected runtime device and the evidence used to select it."""

    torch_device: object
    info: DeviceInfo
    capability: CapabilityReport
    selection: DeviceSelection

    def resolve_precision(self, requested: str) -> tuple[str, str | None]:
        requested = requested.lower()
        if requested in self.capability.supported_dtypes:
            return requested, None
        if "fp32" in self.capability.supported_dtypes:
            return (
                "fp32",
                f"Requested {requested} is not verified on {self.info.id}; using FP32.",
            )
        raise RuntimeError(
            f"Neither requested precision '{requested}' nor FP32 is verified "
            f"on selected device {self.info.id}."
        )


def resolve_device(requested_device: str | None = None) -> ResolvedDevice:
    """Discover, probe, and resolve the configured CAVDE execution device."""
    requested = CONFIG.device if requested_device is None else requested_device
    if requested is not None and requested.lower() in {"auto", "automatic"}:
        requested = None

    devices = DeviceDiscovery.discover()
    reports = [DeviceCapabilityProbe.probe(device) for device in devices]
    selection = DeviceSelector.select(
        devices,
        reports,
        requested_device=requested,
        required_dtype="fp32",
        require_sdpa=CONFIG.use_sdpa,
        allow_cpu_fallback=CONFIG.allow_cpu_fallback,
    )
    if not selection.success:
        details = "\n".join(selection.diagnostics)
        raise RuntimeError(f"UGS could not resolve a usable device.\n{details}")

    info = selection.selected_device
    capability = next(report for report in reports if report.device_id == info.id)

    if info.backend in {"cuda", "rocm"}:
        target = torch.device(f"cuda:{info.device_index or 0}")
    elif info.backend == "directml":
        import torch_directml

        target = torch_directml.device(info.device_index or 0)
    elif info.backend == "mps":
        target = torch.device("mps")
    elif info.backend == "cpu":
        target = torch.device("cpu")
    else:
        target = torch.device(f"{info.backend}:{info.device_index or 0}")

    return ResolvedDevice(
        torch_device=target,
        info=info,
        capability=capability,
        selection=selection,
    )



def place_model(model, runtime_device: ResolvedDevice):
    """Move a model to the selected device with a clear placement error."""
    try:
        return model.to(runtime_device.torch_device)
    except RuntimeError as error:
        raise RuntimeError(
            f"Could not place model on {runtime_device.info.id} "
            f"({runtime_device.info.name}): {error}"
        ) from error



def inspect_device_inventory() -> tuple[list[DeviceInfo], list[CapabilityReport]]:
    """Return one discovery snapshot and its corresponding capability reports."""
    devices = DeviceDiscovery.discover()
    reports = [DeviceCapabilityProbe.probe(device) for device in devices]
    return devices, reports


def torch_device_for(info: DeviceInfo):
    """Map a verified UGS backend identifier to its PyTorch device handle."""
    if info.backend in {"cuda", "rocm"}:
        return torch.device(f"cuda:{info.device_index or 0}")
    if info.backend == "directml":
        import torch_directml

        return torch_directml.device(info.device_index or 0)
    if info.backend == "mps":
        return torch.device("mps")
    if info.backend == "cpu":
        return torch.device("cpu")
    return torch.device(f"{info.backend}:{info.device_index or 0}")


def resolved_device_for(
    info: DeviceInfo,
    capability: CapabilityReport,
) -> ResolvedDevice:
    selection = DeviceSelector.select(
        [info],
        [capability],
        requested_device=info.id,
        required_dtype="fp32",
        require_sdpa=CONFIG.use_sdpa,
        allow_cpu_fallback=False,
    )
    if not selection.success:
        raise RuntimeError("\n".join(selection.diagnostics))
    return ResolvedDevice(
        torch_device=torch_device_for(info),
        info=info,
        capability=capability,
        selection=selection,
    )
