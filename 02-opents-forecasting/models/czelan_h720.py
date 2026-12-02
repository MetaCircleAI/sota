"""CzeLan, 512 -> 720 (30-minute data).

Both experts share one design (independent weights): 16 patch tokens of 32
steps, processed in parallel by a feature MLP and by self-attention; the two
branches are combined by a scaled sum before the readout.
"""
from torch import nn

from .blocks import FeatureMLP, SelfAttention, StreamHead, check_input, patch_tokens, scaled_sum

PATCH = 32


class Expert(nn.Module):
    def __init__(self, moving_avg=None, series_decomp=None):
        super().__init__()
        self.patches = StreamHead(PATCH, 512 // PATCH)
        self.mlp = FeatureMLP()
        self.attention = SelfAttention()

    def forward(self, x):
        check_input(x)
        if x.shape[0] == 0:
            return x.new_empty((0, 512, 1))
        tokens = self.patches.embed(patch_tokens(x.squeeze(-1), PATCH))
        merged = scaled_sum([self.mlp(tokens), self.attention(tokens)])
        return sum([self.patches.readout(merged)]).unsqueeze(-1)


def build_experts(moving_avg, series_decomp):
    return nn.ModuleList([Expert(moving_avg, series_decomp), Expert(moving_avg, series_decomp)])
