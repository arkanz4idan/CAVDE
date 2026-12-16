from __future__ import annotations

import json
from pathlib import Path

from torch.utils.data import Dataset

from cavde.config import CONFIG
from cavde.data.reader import DatasetReader


class ConversationDataset(Dataset):
    """Conversation dataset with indexed, on-demand TXT/JSONL reads."""

    def __init__(
        self,
        paths: Path | list[Path],
        tokenizer,
        lazy: bool = True,
        max_length: int | None = None,
    ):
        self.tokenizer = tokenizer
        self.max_length = (
            CONFIG.max_sequence_length if max_length is None else max_length
        )
        if self.max_length < 2:
            raise ValueError("max_length must be >= 2")

        if isinstance(paths, (str, Path)):
            paths = [Path(paths)]
        else:
            paths = [Path(path) for path in paths]

        self.lazy = lazy and all(
            path.suffix.lower() in {".txt", ".jsonl"} for path in paths
        )
        self.files: list[Path] = []
        self.index: list[tuple[int, int]] = []
        self.samples: list[dict] = []

        if self.lazy:
            self.files = paths
            for file_index, path in enumerate(self.files):
                self._index_file(file_index, path)
        else:
            for path in paths:
                for sample in DatasetReader(path):
                    self.samples.append(self._encode_sample(sample))

    def _index_file(self, file_index: int, path: Path) -> None:
        suffix = path.suffix.lower()
        with path.open("rb") as file:
            while True:
                offset = file.tell()
                raw_line = file.readline()
                if not raw_line:
                    break

                line = raw_line.decode("utf-8").strip()
                if not line:
                    continue
                if suffix == ".jsonl" and line.startswith("#"):
                    continue
                if suffix == ".txt" and "|" not in line:
                    raise ValueError(
                        f"{path}: indexed text line is missing '|' separator."
                    )
                self.index.append((file_index, offset))

    def _read_indexed_sample(self, index: int) -> dict:
        file_index, offset = self.index[index]
        path = self.files[file_index]

        with path.open("rb") as file:
            file.seek(offset)
            line = file.readline().decode("utf-8").strip()

        if path.suffix.lower() == ".txt":
            input_text, output_text = line.split("|", 1)
            return {
                "input": input_text.strip(),
                "output": output_text.strip(),
            }

        sample = json.loads(line)
        if not isinstance(sample, dict):
            raise ValueError(f"{path}: JSONL record must be an object.")
        if "input" not in sample or "output" not in sample:
            raise ValueError(f"{path}: JSONL record is missing input/output.")
        return sample

    def _encode_sample(self, sample: dict) -> dict:
        bos = self.tokenizer.vocab.token_to_id["<BOS>"]
        eos = self.tokenizer.vocab.token_to_id["<EOS>"]
        sep = self.tokenizer.vocab.token_to_id["<SEP>"]

        input_tokens = self.tokenizer.encode(
            sample["input"],
            add_special_tokens=False,
        )
        output_tokens = self.tokenizer.encode(
            sample["output"],
            add_special_tokens=False,
        )

        # input_ids has one fewer token than the complete shifted sequence.
        # Reserve BOS, SEP and EOS, then prioritize retaining the target text.
        content_budget = self.max_length - 2
        output_tokens = output_tokens[:content_budget]
        input_budget = content_budget - len(output_tokens)
        input_tokens = input_tokens[:input_budget]

        sequence = [bos] + input_tokens + [sep] + output_tokens + [eos]
        input_ids = sequence[:-1]
        labels = sequence[1:]

        return {
            "input_ids": input_ids,
            "labels": labels,
            "attention_mask": [1] * len(input_ids),
        }

    def __len__(self):
        return len(self.index) if self.lazy else len(self.samples)

    def __getitem__(self, index):
        if self.lazy:
            sample = self._read_indexed_sample(index)
            return self._encode_sample(sample)
        return self.samples[index]
