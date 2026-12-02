"""Small building blocks shared by the released expert networks."""
from __future__ import annotations

import math

import torch
from torch import nn

WIDTH = 64  # hidden width of every expert
INPUT_LENGTH = 512  # look-back window


def scaled_sum(tensors):
    """Sum of several equally shaped tensors divided by sqrt(count)."""
    if len(tensors) == 1:
        return tensors[0]
    return torch.stack(tensors, dim=0).sum(dim=0) / math.sqrt(len(tensors))


def patch_tokens(x, patch):
    """[M, 512] -> [M, 512 / patch, patch]: consecutive non-overlapping patches."""
    return x.reshape(x.size(0), INPUT_LENGTH // patch, patch)


def phase_tokens(x, period, points):
    """[M, 512] -> [M, period, points / period]: one token per phase of the period,
    built from the most recent ``points`` steps (a whole number of cycles)."""
    return x[:, -points:].reshape(x.size(0), points // period, period).transpose(1, 2)


class StreamHead(nn.Module):
    """Token embedding (input side) and flatten-project readout (output side)."""

    def __init__(self, token_features, tokens):
        super().__init__()
        self.embed = nn.Linear(token_features, WIDTH)
        nn.init.constant_(self.embed.weight, 1 / token_features)
        rank = next(r for r in (16, 32, 64) if tokens * r >= 64)
        self.reduce = nn.Linear(WIDTH, rank)
        self.project = nn.Linear(tokens * rank, INPUT_LENGTH)

    def readout(self, tokens):
        return self.project(self.reduce(tokens).flatten(start_dim=1))


class FeatureMLP(nn.Module):
    """Pre-norm residual MLP over the hidden features of every token."""

    def __init__(self):
        super().__init__()
        self.norm = nn.LayerNorm(WIDTH)
        self.mlp = nn.Sequential(nn.Linear(WIDTH, 4 * WIDTH), nn.GELU(), nn.Linear(4 * WIDTH, WIDTH))

    def forward(self, x):
        return x + self.mlp(self.norm(x))


class TokenMLP(nn.Module):
    """Pre-norm residual MLP that mixes information across tokens."""

    def __init__(self, tokens):
        super().__init__()
        self.norm = nn.LayerNorm(WIDTH)
        self.mlp = nn.Sequential(nn.Linear(tokens, 2 * tokens), nn.GELU(), nn.Linear(2 * tokens, tokens))

    def forward(self, x):
        return x + self.mlp(self.norm(x).transpose(1, 2)).transpose(1, 2)


class SelfAttention(nn.Module):
    """Pre-norm residual multi-head self-attention over tokens."""

    def __init__(self):
        super().__init__()
        self.norm = nn.LayerNorm(WIDTH)
        self.attention = nn.MultiheadAttention(WIDTH, 4, dropout=0.0, batch_first=True)

    def forward(self, x):
        h = self.norm(x)
        return x + self.attention(h, h, h, need_weights=False)[0]


class CrossAttention(nn.Module):
    """Pre-norm residual attention from query tokens to context tokens."""

    def __init__(self):
        super().__init__()
        self.norm = nn.LayerNorm(WIDTH)
        self.context_norm = nn.LayerNorm(WIDTH)
        self.attention = nn.MultiheadAttention(WIDTH, 4, dropout=0.0, batch_first=True)

    def forward(self, query, context):
        q = self.norm(query)
        return query + self.attention(q, self.context_norm(context), self.context_norm(context),
                                      need_weights=False)[0]


def check_input(x):
    if x.ndim != 3 or x.shape[1:] != (INPUT_LENGTH, 1):
        raise ValueError(f"Expected [M,{INPUT_LENGTH},1], got {tuple(x.shape)}")
