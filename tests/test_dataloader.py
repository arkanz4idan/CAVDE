import json
import tempfile
import unittest
from pathlib import Path

from cavde.data.dataset import ConversationDataset
from cavde.factory import create_dataloader
from cavde.tokenizers.simple import SimpleTokenizer
from cavde.vocabulary import Vocabulary


class TestConversationDataLoader(unittest.TestCase):
    def _make_tokenizer(self, rows):
        vocab = Vocabulary()
        for row in rows:
            vocab.add_text(row["input"])
            vocab.add_text(row["output"])
        vocab.build()
        return SimpleTokenizer(vocab)

    def test_jsonl_dataset_and_batch(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "samples.jsonl"
            rows = [
                {"input": "hello", "output": "world"},
                {"input": "good morning", "output": "good day"},
            ]
            path.write_text(
                "".join(json.dumps(x) + "\n" for x in rows),
                encoding="utf-8",
            )

            tokenizer = self._make_tokenizer(rows)
            dataset = ConversationDataset(path, tokenizer, lazy=True)
            eager = ConversationDataset(path, tokenizer, lazy=False)
            self.assertTrue(dataset.lazy)
            self.assertFalse(eager.lazy)
            self.assertEqual(dataset[0], eager[0])
            loader = create_dataloader(dataset, batch_size=2, shuffle=False)
            batch = next(iter(loader))

            self.assertEqual(len(dataset), 2)
            self.assertEqual(tuple(batch["input_ids"].shape[:1]), (2,))
            self.assertEqual(batch["input_ids"].shape, batch["labels"].shape)
            self.assertEqual(batch["attention_mask"].shape, batch["input_ids"].shape)

    def test_long_sample_is_truncated_to_model_limit_in_lazy_and_eager_modes(self):
        rows = [{
            "input": "one two three four five six seven eight nine ten",
            "output": "alpha beta gamma delta epsilon zeta eta theta",
        }]

        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "long.jsonl"
            path.write_text(
                json.dumps(rows[0]) + "\n",
                encoding="utf-8",
            )
            tokenizer = self._make_tokenizer(rows)
            eos_id = tokenizer.vocab.token_to_id["<EOS>"]
            sep_id = tokenizer.vocab.token_to_id["<SEP>"]

            for lazy in (True, False):
                with self.subTest(lazy=lazy):
                    dataset = ConversationDataset(
                        path,
                        tokenizer,
                        lazy=lazy,
                        max_length=8,
                    )
                    sample = dataset[0]

                    self.assertEqual(len(sample["input_ids"]), 8)
                    self.assertEqual(len(sample["labels"]), 8)
                    self.assertEqual(len(sample["attention_mask"]), 8)
                    self.assertEqual(sample["labels"][-1], eos_id)
                    self.assertIn(sep_id, sample["labels"])


if __name__ == "__main__":
    unittest.main()
