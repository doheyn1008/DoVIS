"""Randomly initialized causal Transformer with tied token embeddings."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from .profiles import Profile


class RotaryPositions(nn.Module):
    def __init__(self, head_dimension, context):
        super().__init__()
        frequencies = 10000 ** (-torch.arange(0, head_dimension, 2, dtype=torch.float32) / head_dimension)
        angles = torch.outer(torch.arange(context, dtype=torch.float32), frequencies)
        self.register_buffer("cosine", angles.cos(), persistent=False)
        self.register_buffer("sine", angles.sin(), persistent=False)

    def forward(self, values):
        length = values.size(-2)
        left, right = values.chunk(2, dim=-1)
        cosine = self.cosine[:length].to(dtype=values.dtype)
        sine = self.sine[:length].to(dtype=values.dtype)
        return torch.cat((left * cosine - right * sine, right * cosine + left * sine), dim=-1)


class Block(nn.Module):
    def __init__(self, profile: Profile):
        super().__init__()
        self.heads = profile.heads
        self.head_dimension = profile.hidden // profile.heads
        self.attention_norm = nn.RMSNorm(profile.hidden, eps=1e-5)
        self.qkv = nn.Linear(profile.hidden, 3 * profile.hidden, bias=False)
        self.attention_output = nn.Linear(profile.hidden, profile.hidden, bias=False)
        self.mlp_norm = nn.RMSNorm(profile.hidden, eps=1e-5)
        self.gate_and_value = nn.Linear(profile.hidden, 2 * profile.mlp, bias=False)
        self.mlp_output = nn.Linear(profile.mlp, profile.hidden, bias=False)

    def forward(self, inputs, positions):
        batch, length, width = inputs.shape
        projections = self.qkv(self.attention_norm(inputs))
        query, key, value = projections.reshape(
            batch, length, 3, self.heads, self.head_dimension
        ).permute(2, 0, 3, 1, 4).unbind(0)
        attention = F.scaled_dot_product_attention(
            positions(query), positions(key), value, is_causal=True
        )
        residual = inputs + self.attention_output(attention.transpose(1, 2).reshape(batch, length, width))
        gate, values = self.gate_and_value(self.mlp_norm(residual)).chunk(2, dim=-1)
        return residual + self.mlp_output(F.silu(gate) * values)


class Decoder(nn.Module):
    def __init__(self, profile: Profile, context=512):
        super().__init__()
        if type(context) is not int or context < 1:
            raise ValueError("Context must be a positive integer")
        self.context = context
        self.embedding = nn.Embedding(profile.vocabulary, profile.hidden)
        self.positions = RotaryPositions(profile.hidden // profile.heads, context)
        self.blocks = nn.ModuleList(Block(profile) for _ in range(profile.layers))
        self.output_norm = nn.RMSNorm(profile.hidden, eps=1e-5)

        for module in self.modules():
            if isinstance(module, (nn.Linear, nn.Embedding)):
                nn.init.normal_(module.weight, std=0.02)
        for block in self.blocks:
            for projection in (block.attention_output, block.mlp_output):
                nn.init.normal_(projection.weight, std=0.02 / math.sqrt(2 * profile.layers))

    def forward(self, tokens):
        if tokens.ndim != 2 or not 1 <= tokens.size(1) <= self.context:
            raise ValueError("Tokens must have shape (batch, sequence) within the configured context")
        hidden = self.embedding(tokens)
        for block in self.blocks:
            hidden = block(hidden, self.positions)
        return F.linear(self.output_norm(hidden), self.embedding.weight)
