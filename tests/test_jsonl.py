import json
import tempfile
import unittest
from pathlib import Path

from cavde.data.reader import DatasetReader


class TestJSONLReader(unittest.TestCase):
    def test_reads_records_and_skips_comments(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "data.jsonl"
            path.write_text(
                '# comment\n\n' + json.dumps({"input": "a", "output": "b"}) + '\n',
                encoding="utf-8",
            )
            self.assertEqual(list(DatasetReader(path)),
                             [{"input": "a", "output": "b"}])

    def test_rejects_invalid_json(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "bad.jsonl"
            path.write_text('{bad json}\n', encoding="utf-8")
            with self.assertRaises(ValueError):
                list(DatasetReader(path))


if __name__ == "__main__":
    unittest.main()
