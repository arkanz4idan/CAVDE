from __future__ import annotations

from pathlib import Path

import torch

from cavde.checkpoint import Checkpoint
from cavde.config import CONFIG
from cavde.data.dataset import ConversationDataset
from cavde.factory import (
    apply_inference_precision,
    create_dataloader,
    create_loss_function,
    create_model,
    create_tokenizer_from_vocab,
    quantize_model,
    resolve_device,
    place_model,
)
from cavde.validator import ValidationEngine
from cavde.vocabulary import Vocabulary


def evaluate():
    requested_device = (
        "cpu"
        if CONFIG.inference_quantization.lower() == "int8"
        and CONFIG.device.lower() in {"auto", "automatic"}
        else None
    )
    runtime_device = resolve_device(requested_device)
    inference_precision, precision_warning = runtime_device.resolve_precision(CONFIG.inference_precision)
    print(f"UGS Device : {runtime_device.info.name} ({runtime_device.info.backend})")
    for message in runtime_device.selection.diagnostics:
        print(f"UGS       : {message}")
    if precision_warning:
        print(f"Precision : {precision_warning}")
    vocab_path = Path("checkpoints/vocab.json")
    dataset_path = Path("datasets/chat.jsonl")

    if not vocab_path.exists():
        print("Vocabulary not found:", vocab_path)
        return
    if not dataset_path.exists():
        print("Evaluation dataset not found:", dataset_path)
        return

    vocab = Vocabulary()
    vocab.load(vocab_path)
    tokenizer = create_tokenizer_from_vocab(vocab)

    dataset = ConversationDataset(
        dataset_path,
        tokenizer,
        lazy=True,
    )
    loader = create_dataloader(
        dataset,
        batch_size=CONFIG.batch_size,
        shuffle=False,
    )

    checkpoint = Checkpoint()
    if not checkpoint.has_last():
        print("No trained checkpoint found.")
        return

    try:
        with torch.device("meta"):
            model = create_model(vocab_size=len(vocab))
        state = checkpoint.load_last(model, mmap=True, assign=True)
    except Exception as error:
        print(f"mmap load fallback: {error}")
        model = create_model(vocab_size=len(vocab))
        state = checkpoint.load_last(model, mmap=False)

    epoch = state.get("epoch")
    checkpoint_loss = state.get("loss")
    del state

    quantization = CONFIG.inference_quantization.lower()
    if quantization == 'int8' and runtime_device.info.backend != 'cpu':
        raise RuntimeError('Dynamic INT8 inference quantization is CPU-only; select CPU explicitly.')
    if quantization not in {"none", "fp32"}:
        model = quantize_model(model, quantization)
    else:
        model = apply_inference_precision(model, inference_precision)

    model = place_model(model, runtime_device)
    model.eval()
    validator = ValidationEngine(
        model=model,
        criterion=create_loss_function(),
        device=runtime_device.torch_device,
    )
    loss = validator.validate(loader)

    print()
    print("=" * 50)
    print("          CAVDE EXPERIMENTAL EVALUATION")
    print("=" * 50)
    print("Samples          :", len(dataset))
    print("Vocabulary       :", len(vocab))
    print("Checkpoint epoch :", epoch)
    print("Checkpoint loss  :", checkpoint_loss)
    print("Evaluation loss  :", f"{loss:.6f}")
