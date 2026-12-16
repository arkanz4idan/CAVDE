import unittest

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from cavde.data.collate import ConversationCollator
from cavde.validator import ValidationEngine


class TinyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(16, 8)
        self.output = nn.Linear(8, 16)

    def forward(self, input_ids, mask=None):
        return self.output(self.embedding(input_ids))


class TestValidationEngine(unittest.TestCase):
    def test_returns_finite_loss(self):
        samples = [
            {"input_ids": [1, 2], "labels": [2, 3], "attention_mask": [1, 1]},
            {"input_ids": [3], "labels": [4], "attention_mask": [1]},
        ]
        loader = DataLoader(samples, batch_size=2, collate_fn=ConversationCollator())
        engine = ValidationEngine(TinyModel(), nn.CrossEntropyLoss(ignore_index=0))
        loss = engine.validate(loader)
        self.assertTrue(torch.isfinite(torch.tensor(loss)))


class TestValidationFailureHandling(unittest.TestCase):
    def test_device_failure_restores_previous_training_mode(self):
        class FailingModel(TinyModel):
            def forward(self, input_ids, mask=None):
                raise RuntimeError("simulated device loss")

        model = FailingModel().train()
        samples = [
            {"input_ids": [1, 2], "labels": [2, 3], "attention_mask": [1, 1]},
        ]
        loader = DataLoader(samples, batch_size=1, collate_fn=ConversationCollator())
        engine = ValidationEngine(model, nn.CrossEntropyLoss(ignore_index=0))

        with self.assertRaisesRegex(RuntimeError, "Validation failed on device cpu"):
            engine.validate(loader)

        self.assertTrue(model.training)


if __name__ == "__main__":
    unittest.main()
