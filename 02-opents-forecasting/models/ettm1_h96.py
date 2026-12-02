"""ETTm1, 512 -> 96 (15-minute data).

Expert A: daily (96-step) and half-daily (48-step) phase streams, each read out
directly. Expert B: daily phase stream followed by a feature MLP.
Phase streams use the most recent 480 steps (five days).
"""
from torch import nn

from .blocks import FeatureMLP, StreamHead, check_input, phase_tokens

POINTS = 480
DAY, HALF_DAY = 96, 48


class ExpertA(nn.Module):
    def __init__(self, moving_avg=None, series_decomp=None):
        super().__init__()
        self.daily = StreamHead(POINTS // DAY, DAY)
        self.half_daily = StreamHead(POINTS // HALF_DAY, HALF_DAY)

    def forward(self, x):
        check_input(x)
        if x.shape[0] == 0:
            return x.new_empty((0, 512, 1))
        flat = x.squeeze(-1)
        daily = self.daily.embed(phase_tokens(flat, DAY, POINTS))
        half_daily = self.half_daily.embed(phase_tokens(flat, HALF_DAY, POINTS))
        return sum([self.daily.readout(daily), self.half_daily.readout(half_daily)]).unsqueeze(-1)


class ExpertB(nn.Module):
    def __init__(self, moving_avg=None, series_decomp=None):
        super().__init__()
        self.daily = StreamHead(POINTS // DAY, DAY)
        self.mlp = FeatureMLP()

    def forward(self, x):
        check_input(x)
        if x.shape[0] == 0:
            return x.new_empty((0, 512, 1))
        flat = x.squeeze(-1)
        daily = self.mlp(self.daily.embed(phase_tokens(flat, DAY, POINTS)))
        return sum([self.daily.readout(daily)]).unsqueeze(-1)


def build_experts(moving_avg, series_decomp):
    return nn.ModuleList([ExpertA(moving_avg, series_decomp), ExpertB(moving_avg, series_decomp)])
