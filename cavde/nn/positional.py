from __future__ import annotations

import math

import torch
import torch.nn as nn


class PositionalEncoding(nn.Module):
    def __init__(
        self,
        d_model: int,
        max_length: int = 4096,
    ):
        super().__init__()
        if max_length < 1:
            raise ValueError("max_length must be >= 1")
        self.d_model = d_model
        self.max_length = max_length
        self.register_buffer(
            "pe",
            self._build_encoding(torch.device("cpu"), torch.float32),
            persistent=False,
        )

    def _build_encoding(self, device, dtype):
        pe = torch.zeros(
            self.max_length,
            self.d_model,
            device=device,
            dtype=torch.float32,
        )
        position = torch.arange(
            0,
            self.max_length,
            device=device,
            dtype=torch.float32,
        ).unsqueeze(1)
        div = torch.exp(
            torch.arange(
                0,
                self.d_model,
                2,
                device=device,
                dtype=torch.float32,
            )
            * (-math.log(10000.0) / self.d_model)
        )
        pe[:, 0::2] = torch.sin(position * div)
        pe[:, 1::2] = torch.cos(position * div)
        return pe.unsqueeze(0).to(dtype=dtype)

    def forward(self, x):
        sequence_length = x.size(1)
        if sequence_length > self.max_length:
            raise ValueError(
                f"Input sequence length {sequence_length} exceeds positional "
                f"encoding limit {self.max_length}. Reduce the dataset "
                "max_length or increase the model max_sequence_length."
            )

        if (
            self.pe.is_meta
            or self.pe.device != x.device
            or self.pe.dtype != x.dtype
        ):
            self.pe = self._build_encoding(x.device, x.dtype)
        return x + self.pe[:, :sequence_length].to(dtype=x.dtype)
