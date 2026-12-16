import tempfile
import unittest
from pathlib import Path

import torch

from cavde.checkpoint import Checkpoint


class TestCheckpoint(unittest.TestCase):
    def test_save_and_load_round_trip(self):
        with tempfile.TemporaryDirectory() as temp:
            model = torch.nn.Linear(4, 3)
            optimizer = torch.optim.AdamW(model.parameters())
            manager = Checkpoint(Path(temp))
            manager.save(model, optimizer, None, 2, 1.25, "state.pt")

            restored = torch.nn.Linear(4, 3)
            restored_optimizer = torch.optim.AdamW(restored.parameters())
            state = manager.load("state.pt", restored, restored_optimizer)

            self.assertEqual(state["epoch"], 2)
            self.assertAlmostEqual(state["loss"], 1.25)
            for expected, actual in zip(model.parameters(), restored.parameters()):
                self.assertTrue(torch.equal(expected, actual))


    def test_mmap_assign_loads_into_meta_model(self):
        with tempfile.TemporaryDirectory() as temp:
            source = torch.nn.Linear(4, 3)
            source_optimizer = torch.optim.AdamW(source.parameters())
            manager = Checkpoint(Path(temp))
            manager.save(source, source_optimizer, None, 1, 0.5, "mapped.pt")

            with torch.device("meta"):
                restored = torch.nn.Linear(4, 3)

            manager.load("mapped.pt", restored, mmap=True, assign=True)

            self.assertFalse(restored.weight.is_meta)
            self.assertTrue(torch.equal(source.weight, restored.weight))
            self.assertTrue(torch.equal(source.bias, restored.bias))

    def test_assign_rejects_existing_optimizer(self):
        with tempfile.TemporaryDirectory() as temp:
            model = torch.nn.Linear(4, 3)
            optimizer = torch.optim.AdamW(model.parameters())
            manager = Checkpoint(Path(temp))
            manager.save(model, optimizer, None, 1, 0.5, "mapped.pt")
            with self.assertRaises(ValueError):
                manager.load("mapped.pt", model, optimizer, assign=True)


    def test_cavde_meta_model_forward_after_assign(self):
        from cavde.factory import create_model

        with tempfile.TemporaryDirectory() as temp:
            source = create_model(32).eval()
            optimizer = torch.optim.AdamW(source.parameters())
            manager = Checkpoint(Path(temp))
            manager.save(source, optimizer, None, 1, 0.5, "cavde.pt")

            with torch.device("meta"):
                restored = create_model(32).eval()

            manager.load("cavde.pt", restored, mmap=True, assign=True)
            inputs = torch.randint(0, 32, (1, 5))
            with torch.no_grad():
                expected = source(inputs)
                actual = restored(inputs)

            self.assertFalse(any(parameter.is_meta for parameter in restored.parameters()))
            torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
