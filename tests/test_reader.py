import json
import tempfile
import unittest
from pathlib import Path

from cavde.data.reader import DatasetReader


class TestDatasetReader(unittest.TestCase):
    def test_reads_txt(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "data.txt"
            path.write_text("question|answer\n", encoding="utf-8")
            self.assertEqual(list(DatasetReader(path)),
                             [{"input": "question", "output": "answer"}])

    def test_reads_json_array(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "data.json"
            path.write_text(json.dumps([{"input": "q", "output": "a"}]), encoding="utf-8")
            self.assertEqual(list(DatasetReader(path)),
                             [{"input": "q", "output": "a"}])


if __name__ == "__main__":
    unittest.main()
