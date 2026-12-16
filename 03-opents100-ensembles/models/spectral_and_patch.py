"""Spectral, inverted-attention, and multi-scale patch forecasting backbones."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from .custom_models import Forecast, HorizonReadout, RevIN, SeasonalExpert, SparseChannelMix, spectrum
from .ortho_dual_tower import OrthoDualTower, SwiGLU

DENSE_CHANNEL_LIMIT = 64
QUERY_CHUNK = 128


class InvertedAttention(nn.Module):
    """Attend over channel tokens; compress K and V to learned landmarks for wide panels."""

    def __init__(self, channels, width, heads, rank):
        super().__init__()
        self.heads = heads
        self.norm = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, width * 3)
        self.landmarks = None
        if channels > DENSE_CHANNEL_LIMIT:
            self.landmarks = nn.Parameter(torch.empty(rank, channels))
            nn.init.normal_(self.landmarks, std=.25)
        self.output = nn.Linear(width, width)

    def forward(self, hidden):
        batch, channels, width = hidden.shape
        qkv = self.qkv(self.norm(hidden)).reshape(batch, channels, 3, self.heads, width // self.heads)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        if self.landmarks is not None:
            projection = self.landmarks.softmax(-1).to(k.dtype)
            k, v = projection @ k, projection @ v
        blocks = [F.scaled_dot_product_attention(chunk, k, v) for chunk in q.split(QUERY_CHUNK, dim=2)]
        attended = torch.cat(blocks, dim=2).transpose(1, 2).reshape(batch, channels, width)
        return hidden + self.output(attended)


class PatchEncoder(nn.Module):
    """A learned three-tap depthwise temporal convolution on a right-aligned patch sequence."""

    def __init__(self, length, size, width):
        super().__init__()
        self.size = size
        self.pad = -length % size
        features = 4 if width <= 32 else 8
        self.embed = nn.Linear(size, features)
        self.kernel = nn.Parameter(torch.empty(features, 3))
        nn.init.uniform_(self.kernel, -.25, .25)
        self.readout = nn.Linear((length + self.pad) // size * features, width)

    def forward(self, x):
        patches = F.pad(x, (self.pad, 0)).unflatten(-1, (-1, self.size))
        tokens = self.embed(patches).transpose(-1, -2)
        padded = F.pad(tokens, (1, 1))
        kernel = self.kernel.to(tokens.dtype)
        filtered = (padded[..., :-2] * kernel[:, :1] + padded[..., 1:-1] * kernel[:, 1:2]
                    + padded[..., 2:] * kernel[:, 2:])
        return self.readout(F.gelu(tokens + filtered).flatten(-2))


class MultiScalePatchMixerNet(Forecast):
    def __init__(self, length, horizon, channels, cfg):
        super().__init__(length, horizon, channels)
        width = cfg["width"]
        self.scales = nn.ModuleList(PatchEncoder(length, size, width) for size in cfg["patch_sizes"])
        self.seasonal = nn.Linear(min(length, cfg["period"]), width)
        self.mix = InvertedAttention(channels, width, cfg["heads"], cfg["rank"])
        self.head = nn.Sequential(nn.LayerNorm(width), nn.Dropout(cfg["dropout"]), nn.Linear(width, horizon))
        # A linear horizon skip parameterized in factored form on high-channel panels.
        self.skip = (nn.Linear(length, horizon) if channels <= DENSE_CHANNEL_LIMIT else
                     nn.Sequential(nn.Linear(length, width, bias=False), nn.Linear(width, horizon)))

    def predict(self, x):
        hidden = self.seasonal(x[..., -self.seasonal.in_features:])
        hidden = (hidden + sum(scale(x) for scale in self.scales)) / (1 + len(self.scales))
        return self.skip(x) + self.head(self.mix(hidden))


class InvertedChannelFormerNet(Forecast):
    def __init__(self, length, horizon, channels, cfg):
        super().__init__(length, horizon, channels)
        width = cfg["width"]
        self.token = nn.Linear(length, width)
        self.mix = InvertedAttention(channels, width, cfg["heads"], cfg["rank"])
        self.feed_forward = nn.Sequential(nn.LayerNorm(width), SwiGLU(width, 2 * width),
                                          nn.Dropout(cfg["dropout"]))
        self.head = nn.Linear(width, horizon)
        self.recent = nn.ModuleList(nn.Linear(size, width) for size in
                                    sorted({min(length, max(1, cfg["period"] // 2)), min(length, cfg["period"])}))
        self.residual = nn.Linear(width, horizon)
        self.damping = nn.Parameter(torch.tensor(-1.5))

    def predict(self, x):
        hidden = self.mix(self.token(x))
        recent = sum(layer(x[..., -layer.in_features:]) for layer in self.recent) / len(self.recent)
        return self.head(hidden + self.feed_forward(hidden)) + self.damping.sigmoid() * self.residual(recent)


class FrequencyDecomposedRevINNet(Forecast):
    def __init__(self, length, horizon, channels, cfg):
        super().__init__(length, horizon, channels)
        bins = length // 2 + 1
        # Frequencies below half a cycle per nominal period belong to the trend.
        self.register_buffer("low_pass", torch.arange(bins) <= length / (2 * cfg["period"]))
        self.real = nn.Parameter(torch.ones(bins))
        self.imag = nn.Parameter(torch.zeros(bins))
        self.trend = nn.Linear(length, horizon)
        self.seasonal = nn.Sequential(nn.Linear(length, cfg["width"]), nn.GELU(),
                                      nn.Dropout(cfg["dropout"]), nn.Linear(cfg["width"], horizon))
        cycle = min(length, cfg["period"])
        self.register_buffer("phase_index", length - cycle + torch.arange(horizon) % cycle)

    def predict(self, x):
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            freq = torch.fft.rfft(x.float().contiguous(), norm="ortho")
            trend = torch.fft.irfft(freq * self.low_pass, n=x.size(-1), norm="ortho")
            seasonal = torch.fft.irfft(freq * ~self.low_pass * torch.complex(self.real, self.imag),
                                       n=x.size(-1), norm="ortho")
        return self.trend(trend) + seasonal.index_select(-1, self.phase_index) + self.seasonal(seasonal)


class LowRankSpectralDUETNet(Forecast):
    def __init__(self, length, horizon, channels, cfg):
        super().__init__(length, horizon, channels)
        width, period = cfg["width"], min(length, cfg["period"])
        self.bins = min(length // 2 + 1, max(4, round(length / period) * 4), 48)
        self.top_k = cfg["top_k"]
        self.router = nn.Linear(self.bins, 3)
        # Full history, most recent cycle, and low-frequency magnitude are separate experts.
        self.experts = nn.ModuleList(nn.Linear(dim, width) for dim in (length, period, self.bins))
        self.spectral_query = nn.Linear(self.bins, cfg["rank"])
        self.spectral_key = nn.Linear(self.bins, cfg["rank"])
        self.mix_logit = nn.Parameter(torch.tensor(-1.5))
        self.head = HorizonReadout(width, horizon, cfg["dropout"], progressive=True)
        self.aux_loss = None

    def get_aux_loss(self):
        return self.aux_loss

    def predict(self, x):
        batch, channels, length = x.shape
        series = x.reshape(-1, length)
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            spectral = torch.fft.rfft(series.float().contiguous(), norm="ortho")[..., :self.bins].abs().log1p()
        logits = self.router(spectral).float()
        scores, selection = logits.topk(self.top_k, dim=-1)
        weights = scores.softmax(-1)
        hidden = series.new_zeros(batch * channels, self.head.linear.in_features)
        inputs = (series, series[..., -self.experts[1].in_features:], spectral)
        for index, (expert, features) in enumerate(zip(self.experts, inputs)):
            rows, slots = (selection == index).nonzero(as_tuple=True)
            value = F.gelu(expert(features.index_select(0, rows))).float()
            hidden = hidden.index_add(0, rows, weights[rows, slots, None] * value)
        load = F.one_hot(selection.detach(), 3).float().mean((0, 1))
        self.aux_loss = 3 * (load * logits.softmax(-1).mean(0)).sum()
        spectral = spectral.reshape(batch, channels, self.bins)
        hidden = hidden.reshape(batch, channels, -1)
        # The implied sample-specific C x C gate Q K^T has rank <= 32.
        q = self.spectral_query(spectral).float().softmax(-1)
        k = self.spectral_key(spectral).float().softmax(1)
        pooled = k.transpose(1, 2) @ hidden
        return self.head(hidden + self.mix_logit.sigmoid() * (q @ pooled))


class HorizonGatedOrthoDualTower(nn.Module):
    """v2.1 routed and spectral-phase towers with a history-dependent per-lead sigmoid gate."""

    def __init__(self, length, horizon, channels, cfg):
        super().__init__()
        width = cfg["width"]
        norm = "revin_no_affine" if cfg["affine_free"] else "revin"
        self.model = OrthoDualTower(seq_len=length, pred_len=horizon, enc_in=channels, period=cfg["period"],
                                   d_model=width, b_dim=width, d_ff=2 * width, b_ff=2 * width,
                                   e_layers=1, b_layers=1, n_heads=cfg["heads"], num_experts=2, top_k=1,
                                   norm_mode_a=norm, norm_mode_b=norm, lowrank_r=cfg["rank"],
                                   channel_mixer="sdpa" if channels <= DENSE_CHANNEL_LIMIT else "lowrank",
                                   tower_b_mode="spectral_phase", b_use_mixer=True, use_swiglu=True,
                                   dropout=cfg["dropout"], moving_avg=min(length, 25),
                                   spectral_bins=min(length // 2 + 1, 32), horizon_blend=True, p_solo=0.)
        self.gate = nn.Linear(2, 2)
        nn.init.zeros_(self.gate.bias)
        self.register_buffer("lead", torch.linspace(-1., 1., horizon))
        self.recent = min(length, cfg["period"])
        self.aux_loss = None

    def get_aux_loss(self):
        return self.aux_loss

    def forward(self, history):
        x = history.transpose(1, 2).float().contiguous()
        a, stats_a = self.model.norm_a(x)
        b, stats_b = self.model.norm_b(x)
        recent = b[..., -self.recent:]
        features = torch.stack((recent.mean(-1), recent.square().mean(-1)), -1)
        offset, slope = self.gate(features).float().split(1, -1)
        weight = (self.model.blend_logit + offset + self.lead * slope).sigmoid()
        a, self.aux_loss = self.model.tower_a(a)
        b = self.model.tower_b(b)
        return torch.lerp(self.model.norm_a.restore(a, stats_a),
                          self.model.norm_b.restore(b, stats_b), weight).transpose(1, 2).contiguous()


class OrthoDualTowerV21Baseline(nn.Module):
    """The Track 1 control keeps the original checkpoint's model.* names."""

    def __init__(self, length, horizon, channels, cfg):
        super().__init__()
        if (cfg["seq_len"], cfg["pred_len"], cfg["enc_in"]) != (length, horizon, channels):
            raise ValueError("v2.1 configuration dimensions changed")
        if channels >= 1000 and cfg["channel_mixer"] == "sdpa":
            raise ValueError("Dense v2.1 SDPA is outside the high-channel protocol")
        self.model = OrthoDualTower(**cfg)
        self.aux_loss = None

    def forward(self, x):
        output, self.aux_loss = self.model(x, return_aux=True)
        return output

    def get_aux_loss(self):
        return self.aux_loss


SPECTRAL_PATCH_FAMILIES = {
    "MultiScalePatchMixerNet": MultiScalePatchMixerNet,
    "InvertedChannelFormerNet": InvertedChannelFormerNet,
    "FrequencyDecomposedRevINNet": FrequencyDecomposedRevINNet,
    "LowRankSpectralDUETNet": LowRankSpectralDUETNet,
    "HorizonGatedOrthoDualTower": HorizonGatedOrthoDualTower,
    "OrthoDualTowerV21Baseline": OrthoDualTowerV21Baseline,
}
