from __future__ import annotations

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

from .embedding import TokenEmbedding
from .layers import TransformerBlock
from .positional import PositionalEncoding


from .base import BaseModel

class CAVDEModel(BaseModel):

    def __init__(

        self,

        vocab_size: int,

        d_model: int,

        layers: int,

        heads: int,

        feed_forward: int,

        dropout: float,

        max_length: int,

        use_sdpa: bool = True,

        causal_attention: bool = True,

        activation_checkpointing: bool = False,

    ):

        super().__init__()

        self.activation_checkpointing = activation_checkpointing

        self.embedding = TokenEmbedding(

            vocab_size,

            d_model,

        )

        self.position = PositionalEncoding(

            d_model,

            max_length,

        )

        self.blocks = nn.ModuleList(

            [

                TransformerBlock(

                    d_model,

                    heads,

                    feed_forward,

                    dropout,

                    use_sdpa=use_sdpa,

                    causal_attention=causal_attention,

                )

                for _ in range(layers)

            ]

        )

        self.norm = nn.LayerNorm(

            d_model

        )

        self.output = nn.Linear(

            d_model,

            vocab_size,

        )

    def forward(

        self,

        x,

        mask=None,

    ):

        x = self.embedding(x)

        x = self.position(x)

        for block in self.blocks:

            if (
                self.activation_checkpointing
                and self.training
                and torch.is_grad_enabled()
            ):
                x = checkpoint(
                    block,
                    x,
                    mask,
                    use_reentrant=False,
                )
            else:
                x = block(x, mask)

        x = self.norm(x)

        return self.output(x)