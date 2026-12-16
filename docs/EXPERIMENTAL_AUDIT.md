# CAVDE Experimental — Initial Audit

Date: 2026-12-06
Working directory: D:\\CAVDE-Experimental
Reference directory: D:\\CAVDE (READ-ONLY)
Git branch: experimental

## Safety and project rules

- D:\\CAVDE is inspection-only. Never create, edit, delete, rename, move, or change Git state there.
- All experimental changes belong in D:\\CAVDE-Experimental.
- Maintain one Experimental .py counterpart for every Original .py file, with matching relative paths.
- Do not change tasks/ROADMAP.md after it is agreed.
- Preserve the pre-existing modification to checkpoints/vocab.json; do not reset or overwrite it.
- Do not push, publish, or modify the remote repository without a separate explicit request.

## Repository state

- New local branch `experimental` created from local `main` at commit `706fee0`.
- Remote `origin` points to the user's CAVDE GitHub repository.
- Local branch is not pushed.
- Working tree has one pre-existing modification: `checkpoints/vocab.json`.
- Original and Experimental each contain 52 tracked Python files.
- All 52 relative paths match.
- SHA-256 comparison: all 52 corresponding Python files are byte-identical at audit time.
- No changes were made to the Original project.

## Environment

- Windows x64; physical RAM reported: 8,259,121,152 bytes (about 7.69 GiB).
- Experimental virtual environment: Python 3.13.13.
- PyTorch in Experimental venv: 2.12.1+cpu.
- CUDA unavailable in this venv; current execution baseline is CPU.
- PyTorch exposes `torch.load(..., mmap=True)` and SDPA.
- A separate system Python reported Python 3.14.7 / PyTorch 2.9.1+cu126; it is not the project venv and CUDA was unavailable there too.

## Initial baseline checks (before Experimental changes)

- AST parsing passed for all 52 Python files.
- Synthetic model smoke test passed: 4,804,736 parameters with vocab size 128; input [2, 32] produced output [2, 32, 128]; forward and backward completed.
- Existing unittest discovery is not currently healthy: 7 test modules errored during import.
- Causes include stale imports such as CheckpointManager, missing datasets/chat.txt (data/chat.txt exists instead), and tests written as import-time scripts rather than isolated unittest cases.
- Test discovery did not alter test files; Git status remained unchanged except for the pre-existing vocab modification.

## Architecture findings at initial audit

- Model: embedding + sinusoidal positional encoding + 6 Transformer blocks + LayerNorm + output projection.
- Default model dimensions: d_model=256, heads=8, layers=6, feed-forward=1024, max sequence length=256.
- Default batch size=32; default configured vocabulary ceiling=50,000.
- Attention currently materializes QK scores and softmax weights manually; SDPA is a candidate replacement.
- Training engine does not currently pass the batch attention mask into the model.
- Dataset constructor eagerly reads, tokenizes, and retains every sample in a Python list.
- DatasetReader already yields records incrementally, but ConversationDataset consumes the whole iterator.
- Current checkpoint loader uses torch.load without mmap; saved checkpoint contains model, optimizer, scheduler, epoch, and loss.
- Generation recomputes the full prefix on every generated token; KV caching is a possible later architecture experiment, not yet approved as a required parity change.
- Optimizer factory uses AdamW.
- Memory module is currently empty.
- README.md and the YAML config files were empty at audit time; do not infer configuration from them.

## Dataset observations at initial audit

- 25 JSONL files; total on-disk size approximately 11.9 MB.
- 25,278 valid records; zero malformed JSON lines in the audit.
- All observed records have input/output keys.
- Five files are exact duplicates of another file:
  - datasets/input2.jsonl == datasets/input.jsonl
  - datasets/ollama4.jsonl == datasets/ollama1.jsonl
  - datasets/outsections/sec2.jsonl == datasets/300826/sec2.jsonl
  - datasets/outsections/sec3.jsonl == datasets/300826/sec3.jsonl
  - datasets/outsections/sec4.jsonl == datasets/300826/sec4.jsonl
- checkpoints/vocab.json contains 22,767 entries.
- datasets/chat.txt does not exist; data/chat.txt does exist.
- At initial audit, dataset RAM savings had not yet been measured; the later eager-versus-lazy measurement is recorded below.

## Initial correctness risks and current disposition

1. Addressed: train.py now constructs the tokenizer from the vocabulary built from the scanned datasets.
2. The legacy create_tokenizer helper still defaults to datasets/chat.txt; the active training path no longer uses it, so the missing path does not affect the new flow.
3. Addressed: the training and validation engines now forward attention_mask to the model.
4. Addressed in Experimental: causal attention is enabled by default and covered by a future-token isolation test.
5. Addressed: benchmark.py now uses the Checkpoint API and mmap/meta/assign loading.
6. Addressed: the 10 paired test files were rewritten against the current APIs; 25 tests now pass.

These are baseline correctness issues, not memory-optimization wins. Fixes must be isolated and documented so benchmark comparisons remain meaningful.

## Python 1:1 file inventory

Each listed path is paired with the identical relative path under D:\\CAVDE-Experimental:

- benchmark.py
- cavde/checkpoint.py
- cavde/config.py
- cavde/data/collate.py
- cavde/data/collator.py
- cavde/data/conversation.py
- cavde/data/dataloader.py
- cavde/data/dataset.py
- cavde/data/loader.py
- cavde/data/preprocess.py
- cavde/data/reader.py
- cavde/data/statistics.py
- cavde/data/validator.py
- cavde/engine.py
- cavde/factory.py
- cavde/generation.py
- cavde/logger.py
- cavde/losses.py
- cavde/memory.py
- cavde/metrics.py
- cavde/nn/attention.py
- cavde/nn/base.py
- cavde/nn/brain.py
- cavde/nn/embedding.py
- cavde/nn/feedforward.py
- cavde/nn/layers.py
- cavde/nn/positional.py
- cavde/scheduler.py
- cavde/tokenizers/__init__.py
- cavde/tokenizers/base.py
- cavde/tokenizers/normalizer.py
- cavde/tokenizers/simple.py
- cavde/trainer.py
- cavde/utils.py
- cavde/validation.py
- cavde/validator.py
- cavde/vocabulary.py

- chat.py
- evaluate.py
- export.py
- main.py
- tests/test_checkpoint.py
- tests/test_dataloader.py
- tests/test_engine.py
- tests/test_generation.py
- tests/test_jsonl.py
- tests/test_reader.py
- tests/test_tokenizer.py
- tests/test_trainer.py
- tests/test_validation.py
- tests/test_validator.py
- train.py

## Next engineering sequence

1. Preserve and re-check the current working tree before each change.
2. Establish a reproducible baseline benchmark with fixed model config, seed, synthetic input, dataset subset, and CPU thread count.
3. Repair or replace the stale test harness inside Experimental only; do not edit Original tests.
4. Correct data/vocabulary/attention-mask correctness issues in an isolated parity-preparation step, with tests.
5. Implement and benchmark storage loading: mmap checkpoint path, meta initialization, assign=True; verify optimizer creation order and checkpoint compatibility.
6. Implement streaming dataset access with bounded prefetch/buffer and compare against eager loading.
7. Implement SDPA and verify numerical/output equivalence within tolerances.
8. Evaluate CPU-appropriate precision and quantization backends; keep unsupported formats optional with safe fallbacks.
9. Add training memory controls: activation checkpointing, gradient accumulation, and optimizer-state strategy.
10. Benchmark each optimization independently, then combined; retain only improvements that pass correctness tests.

Implementation progress and measured results are recorded below. The existing tasks/ROADMAP.md has not been edited.

## Measured training-step baseline

A second isolated CPU measurement used the project's default model dimensions with vocab size 22,767, seed 42, 4 CPU threads, batch 2, and sequence length 64:

- Parameter count: 16,418,543.
- FP32 parameter storage estimate: 62.63 MiB (weights only).
- Process working set before model creation: 196.63 MiB.
- Working set after model creation: 341.34 MiB.
- Working set after one AdamW training step: 596.13 MiB.
- Peak working set during that run: 607.21 MiB.
- Loss: 10.232766.

This is a small synthetic training-step baseline, not a full-dataset or default-batch benchmark. Future comparisons must use the same seed, vocab, batch, sequence length, thread count, and software environment.

## Experimental implementation progress — 2026-12-06

The following work has been applied only to D:\\CAVDE-Experimental. The Original folder was not written to.

### Implemented

- Checkpoint loading: `torch.load(mmap=True, weights_only=True)`.
- Inference loading: meta-device model construction plus `load_state_dict(assign=True)`; non-persistent positional encodings are materialized lazily after meta loading.
- Checkpoint fallback: regular loading remains available if mmap loading fails.
- SSD-backed dataset access: TXT/JSONL datasets are indexed by byte offsets and read/tokenized on demand. JSON arrays use the eager compatibility path.
- DataLoader controls: configurable worker count, prefetch factor, and CUDA-only pin memory; defaults remain conservative for low RAM.
- Attention: SDPA with a manual fallback; causal attention and padding masks are applied.
- Training correctness: the attention mask now reaches the model; the tokenizer is built from the vocabulary generated from the scanned dataset.
- Training memory: activation checkpointing, gradient accumulation (including correct partial-window flushing), BF16/FP16 autocast options, and selectable Adafactor.
- Inference options: FP32/FP16/BF16 casting and optional dynamic INT8 quantization. INT4 has an optional torchao adapter.
- Memory reporting: system RAM, process RSS/peak RSS, and estimated model tensor storage.
- Generation: return only newly generated tokens, not the prompt.
- Entry points: benchmark/evaluate use the current checkpoint and vocabulary APIs; export now points to last.pt.
- Test harness: the existing 10 paired test files now use unittest and cover the active APIs.

### Current low-memory defaults

- Batch size: 4.
- Gradient accumulation: 8 (effective batch size 32).
- Activation checkpointing: enabled.
- SSD/lazy dataset mode: enabled.
- DataLoader workers: 0; prefetch is available when workers are explicitly enabled.
- SDPA and causal attention: enabled.
- Training precision: FP32 by default.
- Optimizer: AdamW by default; Adafactor is selectable.
- Inference precision: FP32 by default.
- Quantization: off by default.

### Verification

- 25/25 unittest tests passed on Python 3.13.13 / PyTorch 2.12.1+cpu.
- All entrypoint modules imported successfully.
- `main.py --help` passed.
- `main.py evaluate` exited cleanly and correctly reported that no trained last.pt checkpoint exists.
- `main.py benchmark` ran successfully with a randomly initialized model because no trained checkpoint exists.
- 52 Original Python paths and 52 Experimental Python paths still match exactly; no extra or missing Python files.
- 28 paired Python files currently differ from Original; the 1:1 path mapping remains intact.
- Original git status shows only its pre-existing `checkpoints/vocab.json` modification; no Original files were changed by this work.
- Experimental retains its `checkpoints/vocab.json` modification; it was not reset or overwritten.
- No commit or push was performed.
- No diff exists for `tasks/ROADMAP.md`.

### Measurements and limitations

- Lazy dataset construction for 25,278 JSONL records added about 1.00 MB process RSS, versus about 64.72 MB for eager tokenized samples in separate runs: approximately 63.7 MB less dataset-object memory for this corpus.
- SDPA matched the manual attention output within test tolerance. On this CPU, attention-only timing was about 1.49x faster at sequence length 256 and 3.95x faster at length 512.
- FP32 inference benchmark: 16,418,543 parameters, estimated model storage 62.63 MiB, 32 generated tokens in 209.71 ms (152.59 tokens/s), process peak RSS about 290.6 MB.
- BF16 reduced parameter storage to roughly half, but this CPU run was slower (54.10 tokens/s) and showed higher process RSS; it is therefore not the default.
- Dynamic INT8 reduced estimated model tensor storage to 32.32 MiB, but this CPU run was slower (30.02 tokens/s) and peak process RSS was about 442.6 MB due to conversion/runtime overhead. It is optional, not the default.
- The installed torch.ao dynamic quantization API emits a deprecation warning. torchao is not installed, so INT4 could not be executed or benchmarked.
- CUDA is unavailable in the current project environment; all measurements are CPU-only.
- The benchmark used random, untrained weights. These results measure runtime behavior, not model quality.
- No training run was started: it would create/overwrite checkpoint artifacts, including the existing vocabulary file. Training must be explicitly started after reviewing that data artifact.
