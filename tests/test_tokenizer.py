import tempfile
import unittest
from pathlib import Path

from cavde.tokenizers.simple import SimpleTokenizer
from cavde.vocabulary import Vocabulary


class TestTokenizer(unittest.TestCase):
    def test_encode_decode_and_vocab_round_trip(self):
        vocab = Vocabulary()
        vocab.add_text("halo dunia")
        vocab.build()
        tokenizer = SimpleTokenizer(vocab)
        encoded = tokenizer.encode("halo dunia")
        self.assertEqual(tokenizer.decode(encoded), "halo dunia")

        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "vocab.json"
            vocab.save(path)
            restored = Vocabulary()
            restored.load(path)
            self.assertEqual(restored.token_to_id, vocab.token_to_id)


if __name__ == "__main__":
    unittest.main()
