import unittest

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from cavde.data.collate import ConversationCollator
from cavde.engine import TrainingEngine
from cavde.trainer import Trainer


class TinyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(16, 8)
        self.output = nn.Linear(8, 16)

    def forward(self, input_ids, mask=None):
        return self.output(self.embedding(input_ids))


class TestTrainer(unittest.TestCase):
    def test_runs_one_epoch(self):
        samples = [
            {"input_ids": [1, 2, 3], "labels": [2, 3, 4], "attention_mask": [1, 1, 1]},
            {"input_ids": [4, 5], "labels": [5, 6], "attention_mask": [1, 1]},
        ]
        loader = DataLoader(samples, batch_size=2, collate_fn=ConversationCollator())
        model = TinyModel()
        optimizer = torch.optim.AdamW(model.parameters())
        engine = TrainingEngine(model, optimizer, nn.CrossEntropyLoss(ignore_index=0))
        trainer = Trainer(engine, loader, epochs=1)
        trainer.train()
        self.assertTrue(all(torch.isfinite(p).all() for p in model.parameters()))


if __name__ == "__main__":
    unittest.main()
