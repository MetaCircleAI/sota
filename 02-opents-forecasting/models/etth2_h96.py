"""ETTh2, 512 -> 96 (hourly data).

Both experts share one design (independent weights). The input is split into
seasonal and trend parts by DUET's moving-average decomposition; each part is
viewed as 168 weekly phase tokens over the last 504 steps (three weeks).
Trend: token MLP then feature MLP. Seasonal: attends to the token-mixed trend,
then self-attention.
"""
from torch import nn

from .blocks import (CrossAttention, FeatureMLP, SelfAttention, StreamHead, TokenMLP,
                     check_input, phase_tokens)

POINTS = 504
WEEK = 168


class Expert(nn.Module):
    def __init__(self, moving_avg, series_decomp):
        super().__init__()
        self.decomp = series_decomp(moving_avg)
        self.seasonal = StreamHead(POINTS // WEEK, WEEK)
        self.trend = StreamHead(POINTS // WEEK, WEEK)
        self.trend_token_mlp = TokenMLP(WEEK)
        self.trend_mlp = FeatureMLP()
        self.seasonal_attend = CrossAttention()
        self.seasonal_attention = SelfAttention()

    def forward(self, x):
        check_input(x)
        if x.shape[0] == 0:
            return x.new_empty((0, 512, 1))
        seasonal, trend = self.decomp(x)
        seasonal = self.seasonal.embed(phase_tokens(seasonal.squeeze(-1), WEEK, POINTS))
        trend = self.trend.embed(phase_tokens(trend.squeeze(-1), WEEK, POINTS))
        trend_mixed = self.trend_token_mlp(trend)
        trend_out = self.trend_mlp(trend_mixed)
        seasonal = self.seasonal_attend(seasonal, trend_mixed)
        seasonal_out = self.seasonal_attention(seasonal)
        return sum([self.seasonal.readout(seasonal_out), self.trend.readout(trend_out)]).unsqueeze(-1)


def build_experts(moving_avg, series_decomp):
    return nn.ModuleList([Expert(moving_avg, series_decomp), Expert(moving_avg, series_decomp)])
