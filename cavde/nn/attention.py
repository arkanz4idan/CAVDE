from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiHeadAttention(nn.Module):
    """Multi-head attention with SDPA and a manual compatibility fallback."""

    def __init__(
        self,
        d_model: int,
        heads: int,
        dropout: float,
        use_sdpa: bool = True,
        causal_attention: bool = True,
    ):
        super().__init__()

        if d_model % heads != 0:
            raise ValueError("d_model harus habis dibagi jumlah head.")

        self.d_model = d_model
        self.heads = heads
        self.head_dim = d_model // heads
        self.use_sdpa = use_sdpa
        self.causal_attention = causal_attention

        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def split_heads(self, x):
        batch, seq, _ = x.shape
        x = x.view(batch, seq, self.heads, self.head_dim)
        return x.transpose(1, 2)

    def merge_heads(self, x):
        batch, heads, seq, dim = x.shape
        x = x.transpose(1, 2)
        return x.reshape(batch, seq, heads * dim)

    @staticmethod
    def _prepare_mask(mask):
        if mask is None:
            return None
        if mask.ndim == 2:
            mask = mask[:, None, None, :]
        elif mask.ndim == 3:
            mask = mask[:, None, :, :]
        return mask.to(dtype=torch.bool)

    def forward(self, x, mask=None):
        q = self.split_heads(self.q_proj(x))
        k = self.split_heads(self.k_proj(x))
        v = self.split_heads(self.v_proj(x))
        attention_mask = self._prepare_mask(mask)
        dropout_p = self.dropout.p if self.training else 0.0

        if self.use_sdpa and hasattr(F, "scaled_dot_product_attention"):
            if self.causal_attention and mask is None:
                out = F.scaled_dot_product_attention(
                    q,
                    k,
                    v,
                    dropout_p=dropout_p,
                    is_causal=True,
                )
            else:
                if self.causal_attention:
                    causal_mask = torch.ones(
                        q.size(-2),
                        k.size(-2),
                        dtype=torch.bool,
                        device=q.device,
                    ).tril()[None, None, :, :]
                    attention_mask = (
                        causal_mask
                        if attention_mask is None
                        else attention_mask & causal_mask
                    )
                out = F.scaled_dot_product_attention(
                    q,
                    k,
                    v,
                    attn_mask=attention_mask,
                    dropout_p=dropout_p,
                )
        else:
            if self.causal_attention:
                causal_mask = torch.ones(
                    q.size(-2),
                    k.size(-2),
                    dtype=torch.bool,
                    device=q.device,
                ).tril()[None, None, :, :]
                attention_mask = (
                    causal_mask
                    if attention_mask is None
                    else attention_mask & causal_mask
                )
            scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
            if attention_mask is not None:
                scores = scores.masked_fill(~attention_mask, float("-inf"))
            attention = F.softmax(scores, dim=-1)
            attention = self.dropout(attention)
            out = attention @ v

        out = self.merge_heads(out)
        return self.out_proj(out)
