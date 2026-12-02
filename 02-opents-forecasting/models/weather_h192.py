"""Weather, 512 -> 192 (10-minute data).

Expert A: daily (144-step, last 432 steps) and half-daily (72-step, last 504
steps) phase streams, each read out directly.
Expert B: an hourly (6-step, last 510 steps) phase stream refined by a feature
MLP, and a whole-window token that attends to the hourly phase tokens and is
then refined by a token MLP.
"""
from torch import nn

from .blocks import (CrossAttention, FeatureMLP, StreamHead, TokenMLP, check_input,
                     patch_tokens, phase_tokens)

DAY, HALF_DAY, HOUR = 144, 72, 6


def tail(period):
    return 512 - 512 % period


class ExpertA(nn.Module):
    def __init__(self, moving_avg=None, series_decomp=None):
        super().__init__()
        self.daily = StreamHead(tail(DAY) // DAY, DAY)
        self.half_daily = StreamHead(tail(HALF_DAY) // HALF_DAY, HALF_DAY)

    def forward(self, x):
        check_input(x)
        if x.shape[0] == 0:
            return x.new_empty((0, 512, 1))
        flat = x.squeeze(-1)
        daily = self.daily.embed(phase_tokens(flat, DAY, tail(DAY)))
        half_daily = self.half_daily.embed(phase_tokens(flat, HALF_DAY, tail(HALF_DAY)))
        return sum([self.daily.readout(daily), self.half_daily.readout(half_daily)]).unsqueeze(-1)


class ExpertB(nn.Module):
    def __init__(self, moving_avg=None, series_decomp=None):
        super().__init__()
        self.hourly = StreamHead(tail(HOUR) // HOUR, HOUR)
        self.window = StreamHead(512, 1)
        self.window_attend = CrossAttention()
        self.hourly_mlp = FeatureMLP()
        self.window_mlp = TokenMLP(1)

    def forward(self, x):
        check_input(x)
        if x.shape[0] == 0:
            return x.new_empty((0, 512, 1))
        flat = x.squeeze(-1)
        hourly = self.hourly.embed(phase_tokens(flat, HOUR, tail(HOUR)))
        window = self.window.embed(patch_tokens(flat, 512))
        window = self.window_attend(window, hourly)
        hourly = self.hourly_mlp(hourly)
        window = self.window_mlp(window)
        return sum([self.hourly.readout(hourly), self.window.readout(window)]).unsqueeze(-1)


def build_experts(moving_avg, series_decomp):
    return nn.ModuleList([ExpertA(moving_avg, series_decomp), ExpertB(moving_avg, series_decomp)])
