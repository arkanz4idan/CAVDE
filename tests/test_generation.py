import unittest

import torch
import torch.nn as nn

from cavde.generation import GreedyGenerator
from cavde.tokenizers.simple import SimpleTokenizer
from cavde.vocabulary import Vocabulary


class DeterministicModel(nn.Module):
    def __init__(self, vocab_size, answer_id, eos_id):
        super().__init__()
        self.anchor = nn.Parameter(torch.zeros(1))
        self.vocab_size = vocab_size
        self.answer_id = answer_id
        self.eos_id = eos_id

    def forward(self, input_ids):
        batch, sequence = input_ids.shape
        logits = torch.full(
            (batch, sequence, self.vocab_size),
            -20.0,
            device=input_ids.device,
        )
        token = self.answer_id if sequence == 2 else self.eos_id
        logits[:, -1, token] = 20.0
        return logits


class TestGeneration(unittest.TestCase):
    def _tokenizer(self):
        vocab = Vocabulary()
        vocab.add_text("prompt answer")
        vocab.build()
        return SimpleTokenizer(vocab)

    def test_generates_answer_then_stops_at_eos(self):
        tokenizer = self._tokenizer()
        model = DeterministicModel(
            len(tokenizer.vocab),
            tokenizer.vocab.token_to_id["answer"],
            tokenizer.vocab.token_to_id["<EOS>"],
        )
        generator = GreedyGenerator(model, tokenizer, max_new_tokens=4)
        self.assertEqual(generator.generate("prompt"), "answer")

    def test_runtime_failure_has_inference_device_context(self):
        class FailingModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.anchor = nn.Parameter(torch.zeros(1))

            def forward(self, input_ids):
                raise RuntimeError("simulated out of memory")

        generator = GreedyGenerator(FailingModel(), self._tokenizer())
        with self.assertRaisesRegex(RuntimeError, "Inference failed on device cpu"):
            generator.generate("prompt")


if __name__ == "__main__":
    unittest.main()
