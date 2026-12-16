from __future__ import annotations

import torch


class ValidationEngine:
    """Validation runner with explicit device placement and failure diagnostics."""

    def __init__(
        self,
        model,
        criterion,
        device="cpu",
    ):
        self.model = model
        self.criterion = criterion
        self.device = torch.device(device)

    @torch.no_grad()
    def validate(self, dataloader):
        was_training = self.model.training
        self.model.eval()
        total_loss = 0.0
        batches = 0

        try:
            for batch in dataloader:
                input_ids = batch["input_ids"].to(self.device)
                labels = batch["labels"].to(self.device)
                attention_mask = batch.get("attention_mask")
                if attention_mask is not None:
                    attention_mask = attention_mask.to(self.device)

                logits = self.model(input_ids, mask=attention_mask)
                loss = self.criterion(
                    logits.reshape(-1, logits.size(-1)),
                    labels.reshape(-1),
                )
                total_loss += loss.item()
                batches += 1
        except RuntimeError as error:
            if was_training:
                self.model.train()
            raise RuntimeError(
                f"Validation failed on device {self.device}: {error}"
            ) from error

        if was_training:
            self.model.train()

        return total_loss / max(batches, 1)
