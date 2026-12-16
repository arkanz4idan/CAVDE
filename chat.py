from __future__ import annotations

from pathlib import Path
import sys

import torch

from cavde.factory import (
    create_model,
    create_tokenizer_from_vocab,
    quantize_model,
    apply_inference_precision,
    resolve_device,
    place_model,
)
from cavde.config import CONFIG

from cavde.generation import GreedyGenerator
from cavde.checkpoint import Checkpoint
from cavde.vocabulary import Vocabulary


def main():

    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

    print("=" * 50)
    print("              CAVDE CHAT")
    print("=" * 50)
    print()

    # ==========================
    # Vocabulary
    # ==========================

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
    print("Loading Vocabulary...")

    vocab = Vocabulary()

    vocab.load(
        Path("checkpoints/vocab.json")
    )

    print(f"Vocabulary Size : {len(vocab)}")
    print("      Ã¢Å“â€œ Vocabulary Ready")

    print()

    # ==========================
    # Tokenizer
    # ==========================

    print("Creating Tokenizer...")

    tokenizer = create_tokenizer_from_vocab(
        vocab
    )

    print("      Ã¢Å“â€œ Tokenizer Ready")

    print()

    # ==========================
    # Model + Memory-Mapped Checkpoint
    # ==========================

    checkpoint = Checkpoint()
    state = None
    model = None

    if checkpoint.has_last():
        print("Creating model structure on meta device...")
        try:
            with torch.device("meta"):
                model = create_model(vocab_size=len(vocab))

            print("Loading Checkpoint with mmap + assign...")
            state = checkpoint.load_last(
                model,
                mmap=True,
                assign=True,
            )
            print("      Ã¢Å“â€œ Checkpoint Ready")
        except Exception as e:
            print(f"Warning: mmap loading failed ({e}). Falling back to regular loading.")
            model = create_model(vocab_size=len(vocab))
            state = None
            try:
                state = checkpoint.load_last(model, mmap=False)
            except Exception as fallback_error:
                print(f"Warning: Could not load checkpoint ({fallback_error}). Using untrained model.")
                state = None
    else:
        print("No checkpoint found.")
        model = create_model(vocab_size=len(vocab))

    print("      Ã¢Å“â€œ Model Ready")
    print()

    print()

    if state is None:

        print("Model : CAVDE-Base (Untrained)")

    else:

        print("Model : CAVDE-Base (Loaded)")
        print(
            f"Epoch : {state['epoch']}"
        )
        print(
            f"Loss  : {state['loss']:.6f}"
        )
        # Keep only the mapped model tensors alive; release optimizer/scheduler state.
        del state

    quantization_mode = CONFIG.inference_quantization.lower()
    if quantization_mode == 'int8' and runtime_device.info.backend != 'cpu':
        raise RuntimeError('Dynamic INT8 inference quantization is CPU-only; select CPU explicitly.')
    if quantization_mode not in {"none", "fp32"}:
        try:
            print(f"Applying {quantization_mode.upper()} inference quantization...")
            model = quantize_model(model, quantization_mode)
            print("      Ã¢Å“â€œ Quantization Ready")
        except Exception as e:
            print(f"Warning: quantization unavailable ({e}); using unquantized model.")
    else:
        precision_mode = inference_precision
        if precision_mode != "fp32":
            try:
                print(f"Applying {precision_mode.upper()} inference precision...")
                model = apply_inference_precision(model, precision_mode)
                print("      Ã¢Å“â€œ Precision Ready")
            except Exception as e:
                print(f"Warning: precision unavailable ({e}); using FP32.")

    print()

    # ==========================
    model = place_model(model, runtime_device)

    # Generator
    # ==========================

    generator = GreedyGenerator(

        model,

        tokenizer,

        temperature=0.8,

        top_k=5,

        top_p=0.9,

    )

    print("Type 'exit' to quit.")
    print()

    while True:

        prompt = input("You : ").strip()

        if not prompt:
            continue

        if prompt.lower() in (
            "exit",
            "quit",
        ):
            break

        answer = generator.generate(
            prompt,
        )

        print()
        print("CAVDE :", answer)
        print()


if __name__ == "__main__":
    raise SystemExit(main())