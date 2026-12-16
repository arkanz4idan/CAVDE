import unittest

import torch
import torch.nn as nn

from cavde.engine import TrainingEngine
from cavde.nn.attention import MultiHeadAttention
from cavde.nn.brain import CAVDEModel
from cavde.config import CONFIG
from cavde.factory import create_optimizer, quantize_model, apply_inference_precision


class TinyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(16, 8)
        self.output = nn.Linear(8, 16)

    def forward(self, input_ids, mask=None):
        return self.output(self.embedding(input_ids))


class TestTrainingEngine(unittest.TestCase):
    def test_train_batch_updates_model(self):
        model = TinyModel()
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        engine = TrainingEngine(model, optimizer, nn.CrossEntropyLoss(ignore_index=0))
        inputs = torch.tensor([[1, 2, 3], [4, 5, 6]])
        labels = torch.tensor([[2, 3, 4], [5, 6, 7]])
        before = model.output.weight.detach().clone()

        loss = engine.train_batch(inputs, labels)

        self.assertTrue(torch.isfinite(torch.tensor(loss)))
        self.assertFalse(torch.equal(before, model.output.weight.detach()))


class TestAttentionSDPA(unittest.TestCase):
    def test_sdpa_matches_manual_attention_with_padding_mask(self):
        torch.manual_seed(7)
        optimized = MultiHeadAttention(32, 4, 0.0, use_sdpa=True).eval()
        manual = MultiHeadAttention(32, 4, 0.0, use_sdpa=False).eval()
        manual.load_state_dict(optimized.state_dict())
        inputs = torch.randn(2, 6, 32)
        mask = torch.tensor([[1, 1, 1, 1, 0, 0], [1, 1, 1, 1, 1, 0]])

        with torch.no_grad():
            expected = manual(inputs, mask)
            actual = optimized(inputs, mask)

        torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-5)

    def test_future_tokens_do_not_change_earlier_attention_output(self):
        torch.manual_seed(9)
        attention = MultiHeadAttention(32, 4, 0.0, causal_attention=True).eval()
        original = torch.randn(1, 6, 32)
        changed = original.clone()
        changed[:, 1:, :] += 10.0

        with torch.no_grad():
            first = attention(original)
            second = attention(changed)

        torch.testing.assert_close(first[:, :1], second[:, :1], rtol=1e-5, atol=1e-6)


class TestActivationCheckpointing(unittest.TestCase):
    def test_checkpointed_forward_and_gradients_match(self):
        torch.manual_seed(11)
        args = (32, 32, 2, 4, 64, 0.0, 32)
        normal = CAVDEModel(*args, activation_checkpointing=False).train()
        checked = CAVDEModel(*args, activation_checkpointing=True).train()
        checked.load_state_dict(normal.state_dict())
        inputs = torch.randint(0, 32, (2, 12))

        normal_output = normal(inputs)
        checked_output = checked(inputs)
        torch.testing.assert_close(checked_output, normal_output, rtol=1e-5, atol=1e-6)

        normal_output.square().mean().backward()
        checked_output.square().mean().backward()
        for expected, actual in zip(normal.parameters(), checked.parameters()):
            torch.testing.assert_close(actual.grad, expected.grad, rtol=1e-4, atol=1e-6)


class TestGradientAccumulation(unittest.TestCase):
    def test_two_micro_batches_match_one_full_batch(self):
        torch.manual_seed(21)
        full_model = TinyModel()
        accumulated_model = TinyModel()
        accumulated_model.load_state_dict(full_model.state_dict())
        full_optimizer = torch.optim.SGD(full_model.parameters(), lr=0.01)
        accumulated_optimizer = torch.optim.SGD(accumulated_model.parameters(), lr=0.01)
        criterion = nn.CrossEntropyLoss(ignore_index=0)
        full_engine = TrainingEngine(full_model, full_optimizer, criterion)
        accumulated_engine = TrainingEngine(
            accumulated_model,
            accumulated_optimizer,
            criterion,
            gradient_accumulation_steps=2,
        )
        inputs = torch.tensor([[1, 2, 3], [4, 5, 6], [7, 8, 9], [2, 3, 4]])
        labels = torch.tensor([[2, 3, 4], [5, 6, 7], [8, 9, 10], [3, 4, 5]])

        full_engine.train_batch(inputs, labels)
        accumulated_engine.train_batch(inputs[:2], labels[:2])
        accumulated_engine.train_batch(inputs[2:], labels[2:])
        accumulated_engine.flush_gradients()

        for expected, actual in zip(full_model.parameters(), accumulated_model.parameters()):
            torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-7)

    def test_partial_accumulation_flush_rescales_gradients(self):
        torch.manual_seed(22)
        full_model = TinyModel()
        partial_model = TinyModel()
        partial_model.load_state_dict(full_model.state_dict())
        full_optimizer = torch.optim.SGD(full_model.parameters(), lr=0.01)
        partial_optimizer = torch.optim.SGD(partial_model.parameters(), lr=0.01)
        criterion = nn.CrossEntropyLoss(ignore_index=0)
        full_engine = TrainingEngine(full_model, full_optimizer, criterion)
        partial_engine = TrainingEngine(
            partial_model,
            partial_optimizer,
            criterion,
            gradient_accumulation_steps=4,
        )
        inputs = torch.tensor([[1, 2, 3], [4, 5, 6]])
        labels = torch.tensor([[2, 3, 4], [5, 6, 7]])

        full_engine.train_batch(inputs, labels)
        partial_engine.train_batch(inputs, labels)
        partial_engine.flush_gradients()

        for expected, actual in zip(full_model.parameters(), partial_model.parameters()):
            torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-7)


class TestOptimizerAndQuantization(unittest.TestCase):
    def test_adafactor_optimizer_is_selectable(self):
        previous = CONFIG.optimizer_type
        try:
            CONFIG.optimizer_type = "adafactor"
            optimizer = create_optimizer(TinyModel())
            self.assertIsInstance(optimizer, torch.optim.Adafactor)
        finally:
            CONFIG.optimizer_type = previous

    def test_int8_quantized_model_runs_on_cpu(self):
        model = CAVDEModel(32, 32, 1, 4, 64, 0.0, 32).eval()
        quantized = quantize_model(model, "int8").eval()
        inputs = torch.randint(0, 32, (1, 6))
        with torch.no_grad():
            output = quantized(inputs)
        self.assertEqual(tuple(output.shape), (1, 6, 32))
        self.assertGreater(
            sum(isinstance(module, torch.ao.nn.quantized.dynamic.Linear)
                for module in quantized.modules()),
            0,
        )


class TestPrecisionModes(unittest.TestCase):
    def test_bf16_cpu_training_step(self):
        model = TinyModel()
        optimizer = torch.optim.AdamW(model.parameters())
        engine = TrainingEngine(
            model,
            optimizer,
            nn.CrossEntropyLoss(ignore_index=0),
            precision="bf16",
        )
        loss = engine.train_batch(
            torch.tensor([[1, 2, 3], [4, 5, 6]]),
            torch.tensor([[2, 3, 4], [5, 6, 7]]),
        )
        self.assertTrue(torch.isfinite(torch.tensor(loss)))

    def test_bf16_inference_cast(self):
        model = CAVDEModel(32, 32, 1, 4, 64, 0.0, 32).eval()
        model = apply_inference_precision(model, "bf16")
        self.assertEqual(next(model.parameters()).dtype, torch.bfloat16)
        with torch.no_grad():
            output = model(torch.randint(0, 32, (1, 5)))
        self.assertEqual(tuple(output.shape), (1, 5, 32))





class TestRuntimeFailureHandling(unittest.TestCase):
    def test_failed_micro_batch_discards_pending_gradients(self):
        class FlakyModel(TinyModel):
            def __init__(self):
                super().__init__()
                self.calls = 0

            def forward(self, input_ids, mask=None):
                self.calls += 1
                if self.calls == 2:
                    raise RuntimeError("simulated device loss")
                return super().forward(input_ids, mask)

        model = FlakyModel()
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
        engine = TrainingEngine(
            model,
            optimizer,
            nn.CrossEntropyLoss(ignore_index=0),
            gradient_accumulation_steps=2,
        )
        inputs = torch.tensor([[1, 2, 3]])
        labels = torch.tensor([[2, 3, 4]])

        engine.train_batch(inputs, labels)
        self.assertEqual(engine._pending_micro_batches, 1)

        with self.assertRaisesRegex(RuntimeError, "pending gradients were discarded"):
            engine.train_batch(inputs, labels)

        self.assertEqual(engine._pending_micro_batches, 0)
        self.assertTrue(all(parameter.grad is None for parameter in model.parameters()))

    def test_model_placement_failure_has_device_context(self):
        class UnplaceableModel(TinyModel):
            def to(self, *args, **kwargs):
                raise RuntimeError("simulated out of memory")

        model = UnplaceableModel()
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
        with self.assertRaisesRegex(RuntimeError, "selected device cpu"):
            TrainingEngine(model, optimizer, nn.CrossEntropyLoss())

if __name__ == '__main__':
    unittest.main()
