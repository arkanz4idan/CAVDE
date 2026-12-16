from __future__ import annotations

from contextlib import nullcontext

import torch


class TrainingEngine:
    """Training runner with accumulation and optional mixed precision."""

    def __init__(
        self,
        model,
        optimizer,
        criterion,
        device: str = "cpu",
        gradient_accumulation_steps: int = 1,
        precision: str = "fp32",
    ):
        if gradient_accumulation_steps < 1:
            raise ValueError("gradient_accumulation_steps must be >= 1")

        precision = precision.lower()
        if precision not in {"fp32", "fp16", "bf16"}:
            raise ValueError(f"Unsupported training precision: {precision}")

        self.model = model
        self.optimizer = optimizer
        self.criterion = criterion
        self.device = torch.device(device)
        self.gradient_accumulation_steps = gradient_accumulation_steps
        self.precision = precision
        self._pending_micro_batches = 0

        try:
            self.model.to(self.device)
        except RuntimeError as error:
            raise RuntimeError(
                f"Could not place the model on selected device {self.device}: {error}"
            ) from error

        self.scaler = torch.amp.GradScaler(
            "cuda",
            enabled=self.device.type == "cuda" and precision == "fp16",
        )

    def _autocast_context(self):
        if self.precision == "fp32":
            return nullcontext()
        dtype = torch.float16 if self.precision == "fp16" else torch.bfloat16
        return torch.autocast(device_type=self.device.type, dtype=dtype)

    def _release_device_cache(self):
        try:
            if self.device.type == "cuda":
                torch.cuda.empty_cache()
            elif self.device.type == "xpu":
                empty_cache = getattr(torch.xpu, "empty_cache", None)
                if callable(empty_cache):
                    empty_cache()
            elif self.device.type == "mps":
                empty_cache = getattr(torch.mps, "empty_cache", None)
                if callable(empty_cache):
                    empty_cache()
        except Exception:
            pass

    def _recover_failed_step(self, operation: str, error: RuntimeError):
        self.optimizer.zero_grad(set_to_none=True)
        self._pending_micro_batches = 0
        self._release_device_cache()
        raise RuntimeError(
            f"Training {operation} failed on device {self.device}; "
            f"pending gradients were discarded to protect training state: {error}"
        ) from error

    def _step_optimizer(self, correction: float = 1.0):
        if self.scaler.is_enabled():
            if correction != 1.0:
                self.scaler.unscale_(self.optimizer)
                for parameter in self.model.parameters():
                    if parameter.grad is not None:
                        parameter.grad.mul_(correction)
            self.scaler.step(self.optimizer)
            self.scaler.update()
        else:
            if correction != 1.0:
                for parameter in self.model.parameters():
                    if parameter.grad is not None:
                        parameter.grad.mul_(correction)
            self.optimizer.step()

        self.optimizer.zero_grad(set_to_none=True)
        self._pending_micro_batches = 0

    def train_batch(
        self,
        input_ids,
        labels,
        attention_mask=None,
    ):
        try:
            self.model.train()
            input_ids = input_ids.to(self.device)
            labels = labels.to(self.device)
            if attention_mask is not None:
                attention_mask = attention_mask.to(self.device)

            if self._pending_micro_batches == 0:
                self.optimizer.zero_grad(set_to_none=True)

            with self._autocast_context():
                logits = self.model(input_ids, mask=attention_mask)
                loss = self.criterion(
                    logits.reshape(-1, logits.size(-1)),
                    labels.reshape(-1),
                )

            scaled_loss = loss / self.gradient_accumulation_steps
            if self.scaler.is_enabled():
                self.scaler.scale(scaled_loss).backward()
            else:
                scaled_loss.backward()

            self._pending_micro_batches += 1
            if self._pending_micro_batches >= self.gradient_accumulation_steps:
                self._step_optimizer()
            return loss.item()
        except RuntimeError as error:
            self._recover_failed_step("batch", error)

    def flush_gradients(self):
        """Apply a final partial accumulation window at epoch end."""
        if self._pending_micro_batches == 0:
            return

        correction = self.gradient_accumulation_steps / self._pending_micro_batches
        try:
            self._step_optimizer(correction=correction)
        except RuntimeError as error:
            self._recover_failed_step("optimizer flush", error)
