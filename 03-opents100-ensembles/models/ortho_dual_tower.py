"""Orthogonal dual-tower forecasting from [batch, time, channels] histories."""

from dataclasses import dataclass, fields
import math
from typing import Literal

import torch
from torch import nn
from torch.nn import functional as F


NormalizerMode = Literal["revin", "revin_no_affine", "subtract_last", "subtract_last_noscale",
                         "damped_anchor", "damped_anchor_noscale", "none"]
MixerMode = Literal["sdpa", "lowrank", "none"]
StructuralMode = Literal["inverted_sdpa", "spectral_phase", "dlinear_anchor", "ewma_anchor"]


@dataclass
class OrthoDualTowerConfig:
    seq_len: int
    pred_len: int
    enc_in: int
    period: int = 1
    d_model: int = 256
    d_ff: int = 512
    e_layers: int = 1
    n_heads: int = 4
    b_dim: int = 256
    b_ff: int = 512
    b_layers: int = 1
    lowrank_r: int = 16
    dropout: float = 0.2
    head_dropout: float = 0.1
    fc_dropout: float = 0.0
    p_solo: float = 0.20
    norm_mode_a: NormalizerMode = "revin"
    norm_mode_b: NormalizerMode = "revin"
    moving_avg: int = 25
    patch_len: int = 16
    spectral_bins: int = 32
    num_experts: int = 2
    top_k: int = 1
    channel_mixer: MixerMode = "sdpa"
    use_spectral_bias: bool = False
    share_ff: bool = False
    tower_b_mode: StructuralMode = "spectral_phase"
    b_use_phase: bool = False
    b_use_mixer: bool = True
    use_swiglu: bool = False
    return_aux: bool = True
    ewma_ridge: float = 1e-4
    progressive_fc_dropout: bool = False
    zero_init_head: bool = False
    horizon_blend: bool = True

    def __post_init__(self):
        dimensions = ("seq_len", "pred_len", "enc_in", "period", "d_model", "d_ff", "e_layers",
                      "n_heads", "b_dim", "b_ff", "b_layers", "lowrank_r", "moving_avg",
                      "patch_len", "spectral_bins")
        for key in dimensions:
            if type(getattr(self, key)) is not int or getattr(self, key) < 1:
                raise ValueError(f"{key} must be a positive integer")
        if (type(self.num_experts) is not int or self.num_experts not in (2, 3, 4)
                or type(self.top_k) is not int or not 1 <= self.top_k <= min(3, self.num_experts)):
            raise ValueError("Expected two to four experts and a valid top-k from one to three")
        modes = NormalizerMode.__args__
        if self.norm_mode_a not in modes or self.norm_mode_b not in modes:
            raise ValueError("Unsupported normalization")
        if self.channel_mixer not in MixerMode.__args__:
            raise ValueError("Unsupported channel mixer")
        if self.tower_b_mode not in StructuralMode.__args__:
            raise ValueError("Unsupported structural tower")
        b_attention = self.channel_mixer == "sdpa" and (
            self.tower_b_mode == "inverted_sdpa"
            or self.tower_b_mode == "spectral_phase" and self.b_use_mixer)
        if not math.isfinite(self.ewma_ridge) or self.ewma_ridge < 0:
            raise ValueError("Expected a finite nonnegative EWMA ridge")
        if (self.channel_mixer == "sdpa" and self.d_model % self.n_heads
                or b_attention and self.b_dim % self.n_heads):
            raise ValueError("Attention width must be divisible by the number of heads")
        for probability in (self.dropout, self.head_dropout, self.fc_dropout):
            if not 0 <= probability < 1:
                raise ValueError("Expected dropout in [0, 1)")
        if not 0 <= self.p_solo <= 0.5:
            raise ValueError("Expected solo probability in [0, 0.5]")


class InstanceNormalizer(nn.Module):
    """Normalize and restore each tower independently using [B, C, L] tensors."""

    def __init__(self, channels, mode):
        super().__init__()
        self.mode = mode
        self.log_gain = nn.Parameter(torch.zeros(channels, 1)) if mode == "revin" else None
        self.bias = nn.Parameter(torch.zeros(channels, 1)) if mode == "revin" else None
        self.anchor_logit = nn.Parameter(torch.zeros(())) if mode.startswith("damped_anchor") else None

    def forward(self, x):
        if self.mode == "none":
            return x, ()
        if self.mode.endswith("_noscale"):
            divisor = 1.0
            mean = x.mean(dim=-1, keepdim=True) if self.anchor_logit is not None else None
        else:
            variance, mean = torch.var_mean(x, dim=-1, unbiased=False, keepdim=True)
            divisor = (variance + 1e-5).sqrt()
        center = mean
        if self.mode.startswith("subtract_last"):
            center = x[..., -1:]
        elif self.anchor_logit is not None:
            center = torch.lerp(mean, x[..., -1:], self.anchor_logit.sigmoid())
        normalized = (x - center) / divisor
        gain = self.log_gain.clamp(-12, 12).exp() if self.log_gain is not None else None
        if gain is not None:
            normalized = normalized * gain + self.bias
        return normalized, (center, divisor, gain)

    def restore(self, y, stats, *, anchor=None):
        y = y.float()
        if anchor is not None:
            raw_last, normalized_last = anchor
            delta = y - normalized_last
            if stats:
                _, divisor, gain = stats
                delta = (delta / gain if gain is not None else delta) * divisor
            return raw_last + delta
        if not stats:
            return y
        center, divisor, gain = stats
        if gain is not None:
            y = (y - self.bias) / gain
        return y * divisor + center


def bounded_periods(seq_len, period):
    periods = sorted({p for p in (period // 2, period, 2 * period, 7 * period)
                      if 2 <= p <= seq_len // 2})
    if 2 <= period <= seq_len and period not in periods:
        periods.append(period)
    return periods or [min(max(period, 1), seq_len)]


def moving_average(x, size):
    """Replicate endpoints and compute a centered moving average in float32."""
    left = (size - 1) // 2
    padded = F.pad(x.float(), (left, size - left - 1), mode="replicate")
    return F.avg_pool1d(padded, size, stride=1)


class PhaseFold(nn.Module):
    """Average same-phase positions, right-aligning the final observed cycle."""

    def __init__(self, length, period, width):
        super().__init__()
        self.period = period
        self.pad = -length % period
        observed = torch.cat((torch.zeros(self.pad), torch.ones(length)))
        self.register_buffer("phase_counts", observed.view(-1, period).sum(0).clamp_min(1))
        self.projection = nn.Linear(period, width)

    def forward(self, x):
        cycles = F.pad(x, (self.pad, 0)).unflatten(-1, (-1, self.period))
        return self.projection(cycles.sum(dim=-2) / self.phase_counts)


class SeasonalTrend(nn.Module):
    def __init__(self, length, width, size):
        super().__init__()
        self.size = size
        self.seasonal = nn.Linear(length, width)
        self.trend = nn.Linear(length, width)

    def forward(self, x):
        trend = moving_average(x, self.size)
        return self.seasonal(x - trend) + self.trend(trend)


class PatchScale(nn.Module):
    def __init__(self, length, size, width):
        super().__init__()
        self.size = min(size, length)
        self.pad = -length % self.size
        features = min(32, width)
        self.embed = nn.Linear(self.size, features)
        # Each feature has an independent three-tap filter across adjacent patches.
        self.kernel = nn.Parameter(torch.empty(features, 3))
        nn.init.uniform_(self.kernel, -1 / math.sqrt(3), 1 / math.sqrt(3))
        self.project = nn.Linear((length + self.pad) // self.size * features, width)

    def forward(self, x):
        patches = F.pad(x, (self.pad, 0), mode="replicate").unflatten(-1, (-1, self.size))
        embedded = self.embed(patches).transpose(-1, -2)
        padded = F.pad(embedded, (1, 1))
        weights = self.kernel.to(embedded.dtype)
        convolved = (padded[..., :-2] * weights[:, 0:1]
                     + padded[..., 1:-1] * weights[:, 1:2]
                     + padded[..., 2:] * weights[:, 2:3])
        return self.project(F.gelu(embedded + convolved).flatten(-2))


class PatchPhase(nn.Module):
    def __init__(self, length, width, patch_len, period):
        super().__init__()
        half = patch_len // 2
        sizes = [patch_len]
        if 0 < half < patch_len and length % half == 0:
            sizes.append(half)
        self.scales = nn.ModuleList(PatchScale(length, size, width) for size in sizes)
        self.phase = PhaseFold(length, min(period, length), width)

    def forward(self, x):
        return (self.phase(x) + sum(scale(x) for scale in self.scales)) / (len(self.scales) + 1)


def low_spectrum(x, bins):
    with torch.amp.autocast(device_type=x.device.type, enabled=False):
        return torch.fft.rfft(x.float().contiguous(), norm="ortho")[..., :bins]


class HarmonicProjection(nn.Module):
    def __init__(self, length, width, spectral_bins):
        super().__init__()
        self.bins = min(length // 2 + 1, spectral_bins)
        self.project = nn.Linear(2 * self.bins, width)

    def forward(self, x):
        spectrum = low_spectrum(x, self.bins)
        return self.project(torch.cat((spectrum.real, spectrum.imag), dim=-1))


class RecentMultiScaleLinear(nn.Module):
    def __init__(self, length, width):
        super().__init__()
        self.recent_len = max(4, length // 4)
        self.full = nn.Linear(length, width)
        self.recent = nn.Linear(self.recent_len, width)

    def forward(self, x):
        recent = x[..., -self.recent_len:]
        if recent.shape[-1] < self.recent_len:
            recent = F.pad(recent, (self.recent_len - recent.shape[-1], 0), mode="replicate")
        return (self.full(x) + self.recent(recent)) * .5


class NoisyTopKRouter(nn.Module):
    """DUET top-k gates with sample CV² of importance and expected load."""

    def __init__(self, length, top_k, experts):
        super().__init__()
        self.top_k = top_k
        self.experts = nn.ModuleList(experts)
        count = len(experts)
        self.gate = nn.Linear(length, count)
        self.noise = nn.Linear(length, count)
        self.noisy_projection = nn.Parameter(torch.eye(count))
        nn.init.zeros_(self.noise.weight)
        nn.init.constant_(self.noise.bias, -1.5)

    @staticmethod
    def cv_squared(x):
        return x.float().var() / (x.float().mean().square() + 1e-10)

    def routing(self, x):
        clean = self.gate(x).float()
        noisy = clean
        if self.training:
            deviation = F.softplus(self.noise(x).float()) + 1e-2
            noisy = clean + torch.randn_like(clean) * deviation
        # DUET projects noisy logits in training and takes cutoffs after softmax.
        logits = (noisy @ self.noisy_projection).float() if self.training else clean
        k = self.top_k
        values, indices = logits.softmax(dim=-1).topk(min(len(self.experts), k + 1), dim=-1)
        weights = values[..., :k]
        weights = weights / (weights.sum(dim=-1, keepdim=True) + 1e-6)
        gates = torch.zeros_like(logits).scatter(-1, indices[..., :k], weights)
        aux = clean.new_zeros(())
        if self.training:
            if k < len(self.experts):
                cutoff = values[..., k:k + 1]
                threshold = torch.where(noisy > cutoff, cutoff, values[..., k - 1:k])
                load = (0.5 * (1.0 + torch.erf((clean - threshold) / (deviation * math.sqrt(2.0))))).sum((0, 1))
            else:
                load = (gates > 0).sum((0, 1))
            aux = self.cv_squared(gates.sum((0, 1))) + self.cv_squared(load)
        return gates, aux

    def forward(self, x):
        gates, aux = self.routing(x)
        features = 0.0
        for index, expert in enumerate(self.experts):
            value = expert(x)
            features = features + value * gates[..., index:index + 1].to(value.dtype)
        return features, aux


class SpectralSimilarityBias(nn.Module):
    """One shared score matrix per sample, computed from 16 features per channel."""

    def __init__(self, length, spectral_bins):
        super().__init__()
        self.bins = min(length // 2 + 1, spectral_bins + 1)
        self.skip_dc = int(self.bins > 1)
        self.query = nn.Linear(self.bins - self.skip_dc, 16, bias=False)
        self.key = nn.Linear(self.bins - self.skip_dc, 16, bias=False)

    def forward(self, x):
        magnitude = low_spectrum(x, self.bins)[..., self.skip_dc:].abs().log1p()
        query = F.normalize(self.query(magnitude).float(), dim=-1, eps=1e-5)
        key = F.normalize(self.key(magnitude).float(), dim=-1, eps=1e-5)
        return query, key


class LowRankChannelMixer(nn.Module):
    """Mix through [B, rank, D] so storage and work scale linearly in channels."""

    def __init__(self, enc_in, lowrank_r):
        super().__init__()
        self.down = nn.Linear(enc_in, lowrank_r, bias=False)
        self.up = nn.Linear(lowrank_r, enc_in, bias=False)
        nn.init.normal_(self.up.weight, std=0.01)

    def forward(self, x):
        return self.up(F.gelu(self.down(x.transpose(1, 2)))).transpose(1, 2)


class SwiGLU(nn.Module):
    def __init__(self, width, hidden):
        super().__init__()
        self.input = nn.Linear(width, 2 * hidden)
        self.output = nn.Linear(hidden, width)

    def forward(self, x):
        value, gate = self.input(x).chunk(2, dim=-1)
        return self.output(value * F.silu(gate))


def feed_forward(width, hidden, swiglu):
    if swiglu:
        return SwiGLU(width, hidden)
    return nn.Sequential(nn.Linear(width, hidden), nn.GELU(), nn.Linear(hidden, width))


class ChannelAttention(nn.Module):
    def __init__(self, width, heads, dropout):
        super().__init__()
        self.heads = heads
        self.dropout = dropout
        self.qkv = nn.Linear(width, 3 * width)
        self.output = nn.Linear(width, width)

    def forward(self, x, bias):
        batch, channels, width = x.shape
        qkv = self.qkv(x).reshape(batch, channels, 3, self.heads, width // self.heads)
        query, key, value = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        scores = None
        if bias is not None:
            left, right = bias
            # Pad before the matrix multiply to preserve aligned SDPA mask strides.
            right = F.pad(right.to(query.dtype), (0, 0, 0, -channels % 8))
            scores = torch.bmm(left.to(query.dtype), right.transpose(1, 2))[..., :channels].unsqueeze(1)
        hidden = F.scaled_dot_product_attention(
            query, key, value, attn_mask=scores, dropout_p=self.dropout if self.training else 0.0)
        return self.output(hidden.transpose(1, 2).reshape(batch, channels, width))


class ChannelBlock(nn.Module):
    def __init__(self, width, ff, dropout, attention=None):
        super().__init__()
        self.attention = attention
        self.attention_norm = nn.LayerNorm(width) if attention is not None else None
        self.ff_norm = nn.LayerNorm(width)
        self.ff = ff
        self.drop = nn.Dropout(dropout)

    def forward(self, x, bias):
        if self.attention is not None:
            x = x + self.drop(self.attention(self.attention_norm(x), bias))
        return x + self.drop(self.ff(self.ff_norm(x)))


class ChannelStack(nn.Module):
    def __init__(self, config, mode, width, hidden, layers, *, share_ff=False, swiglu=False, bias=False):
        super().__init__()
        self.lowrank = LowRankChannelMixer(config.enc_in, config.lowrank_r) if mode == "lowrank" else None
        self.mix_norm = nn.LayerNorm(width) if self.lowrank is not None else None
        self.drop = nn.Dropout(config.dropout)
        self.bias = SpectralSimilarityBias(config.seq_len, config.spectral_bins) if bias and mode == "sdpa" else None
        shared = feed_forward(width, hidden, swiglu) if share_ff else None
        self.blocks = nn.ModuleList(
            ChannelBlock(width, shared if shared is not None else feed_forward(width, hidden, swiglu),
                         config.dropout,
                         ChannelAttention(width, config.n_heads, config.dropout) if mode == "sdpa" else None)
            for _ in range(layers)
        )

    def forward(self, x, history):
        if self.lowrank is not None:
            x = x + self.drop(self.lowrank(self.mix_norm(x)))
        bias = self.bias(history) if self.bias is not None else None
        for block in self.blocks:
            x = block(x, bias)
        return x


class HorizonDropout(nn.Module):
    def __init__(self, horizon, probability):
        super().__init__()
        self.register_buffer("probability", torch.linspace(.5 * probability,
                             min(.95, 1.5 * probability), horizon), persistent=False)

    def forward(self, x):
        if not self.training:
            return x
        keep = torch.rand(x.shape, device=x.device) >= self.probability
        return (x.float() * keep / (1 - self.probability)).to(x.dtype)


class PersistenceResidual(nn.Linear):
    """A small random readout centered on its initialization."""

    def __init__(self, width, horizon):
        super().__init__(width, horizon)
        nn.init.normal_(self.weight, std=1e-3)
        nn.init.zeros_(self.bias)
        self.register_buffer("initial_weight", self.weight.detach().clone())

    def forward(self, x):
        return F.linear(x, self.weight - self.initial_weight, self.bias)


def readout(width, config, *prefix, small=False, persistence=False):
    horizon = config.pred_len
    output = PersistenceResidual(width, horizon) if persistence else nn.Linear(width, horizon)
    if not persistence and (small or config.zero_init_head):
        nn.init.normal_(output.weight, std=1e-3)
        nn.init.zeros_(output.bias)
    layers = [*prefix, output]
    if config.fc_dropout > 0:
        layers.append(HorizonDropout(horizon, config.fc_dropout) if config.progressive_fc_dropout
                      else nn.Dropout(config.fc_dropout))
    return nn.Sequential(*layers)


class RoutedTemporalSpatialTower(nn.Module):
    def __init__(self, config):
        super().__init__()
        length, width = config.seq_len, config.d_model
        experts = [SeasonalTrend(length, width, config.moving_avg),
                   PatchPhase(length, width, config.patch_len, config.period)]
        if config.num_experts >= 3:
            experts.append(HarmonicProjection(length, width, config.spectral_bins))
        if config.num_experts == 4:
            experts.append(RecentMultiScaleLinear(length, width))
        self.router = NoisyTopKRouter(length, config.top_k, experts)
        self.channels = ChannelStack(config, config.channel_mixer, width, config.d_ff,
                                     config.e_layers, share_ff=config.share_ff,
                                     bias=config.use_spectral_bias, swiglu=config.use_swiglu)
        self.persistence = config.tower_b_mode == "ewma_anchor" and config.zero_init_head
        self.head = readout(width, config, nn.LayerNorm(width), nn.Dropout(config.head_dropout),
                            persistence=self.persistence)

    def forward(self, x):
        hidden, aux = self.router(x)
        forecast = self.head(self.channels(hidden, x))
        if self.persistence:
            forecast = x[..., -1:] + forecast
        return forecast, aux


class SpectralPhaseEncoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.length = config.seq_len
        self.moving_avg = config.moving_avg
        self.bins = min(self.length // 2 + 1, config.spectral_bins)
        self.real = nn.Parameter(torch.ones(self.bins))
        self.imaginary = nn.Parameter(torch.zeros(self.bins))
        self.seasonal = nn.Linear(self.length, config.b_dim)
        self.trend = nn.Linear(self.length, config.b_dim)
        periods = bounded_periods(self.length, config.period)
        self.phases = nn.ModuleList(PhaseFold(self.length, period, config.b_dim) for period in periods)

    def forward(self, x):
        trend = moving_average(x, self.moving_avg)
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            spectrum = low_spectrum(x - trend, self.bins)
            response = torch.complex(self.real.float(), self.imaginary.float())
            filtered = torch.fft.irfft(spectrum * response, n=self.length, norm="ortho")
        return (self.seasonal(filtered) + self.trend(trend)
                + sum(fold(x) for fold in self.phases)) / (2 + len(self.phases))


class TrailingEWMA(nn.Module):
    def __init__(self, length):
        super().__init__()
        self.logits = nn.Parameter(torch.tensor([4., 0., 0.]))
        self.correction = nn.Parameter(torch.zeros(()))
        kernels = torch.zeros(3, min(7, length))
        for index, span in enumerate((1, 3, 7)):
            span = min(span, length)
            alpha = 2 / (span + 1)
            decay = torch.tensor([(1 - alpha) ** lag for lag in reversed(range(span))])
            kernels[index, -span:] = decay / decay.sum()
        self.register_buffer("kernels", kernels, persistent=False)

    def forward(self, x):
        last = x[..., -1:]
        recent = x[..., -self.kernels.shape[-1]:] - last
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            average_delta = F.linear(recent.float(), self.kernels.float())
            mixed_delta = (average_delta * self.logits.float().softmax(0)).sum(-1, keepdim=True)
        return last + self.correction * mixed_delta


class ComplementaryStructuralTower(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.mode = config.tower_b_mode
        self.phases = None
        self.channels = None
        self.baseline = None
        length, width = config.seq_len, config.b_dim
        if self.mode == "dlinear_anchor":
            self.kernels = tuple(min(k, length) for k in (5, 15, 25))
            self.seasonal = nn.ModuleList(nn.Linear(length, width) for _ in self.kernels)
            self.trend = nn.ModuleList(nn.Linear(length, width) for _ in self.kernels)
            self.head = readout(width, config, nn.Dropout(config.dropout), small=True)
            return
        if self.mode == "ewma_anchor":
            self.baseline = TrailingEWMA(length)
            self.temporal = nn.Linear(length, width, bias=False)
            self.head = readout(width, config, nn.GELU(), nn.Dropout(config.dropout), persistence=True)
            return
        if self.mode == "inverted_sdpa":
            self.temporal = nn.Linear(length, width)
            if config.b_use_phase:
                self.phases = nn.ModuleList(PhaseFold(length, p, width)
                                            for p in bounded_periods(length, config.period))
            self.channels = ChannelStack(config, config.channel_mixer, width, config.b_ff,
                                         config.b_layers, swiglu=config.use_swiglu)
        else:
            self.temporal = SpectralPhaseEncoder(config)
            if config.b_use_mixer and config.channel_mixer != "none":
                self.channels = ChannelStack(config, config.channel_mixer, width, config.b_ff, 1,
                                             swiglu=config.use_swiglu)
        self.head = readout(width, config, nn.LayerNorm(width), nn.Dropout(config.head_dropout))

    def forward(self, x):
        if self.mode == "dlinear_anchor":
            hidden = 0.
            for size, seasonal, trend in zip(self.kernels, self.seasonal, self.trend):
                smoothed = moving_average(x, size)
                hidden = hidden + seasonal(x - smoothed) + trend(smoothed)
            return self.head(hidden / len(self.kernels))
        hidden = self.temporal(x)
        if self.baseline is not None:
            return self.baseline(x) + self.head(hidden)
        if self.phases is not None:
            hidden = hidden + sum(fold(x) for fold in self.phases) / len(self.phases)
        if self.channels is not None:
            hidden = self.channels(hidden, x)
        return self.head(hidden)


class OrthoDualTower(nn.Module):
    def __init__(self, configs=None, *, seq_len=None, pred_len=None, enc_in=None, period=None, **kwargs):
        super().__init__()
        if configs is not None and (kwargs or any(v is not None for v in (seq_len, pred_len, enc_in, period))):
            raise TypeError("Pass a config object or keyword settings")
        if configs is None:
            settings = dict(kwargs, seq_len=seq_len, pred_len=pred_len, enc_in=enc_in)
            if period is not None:
                settings["period"] = period
        else:
            source = configs if isinstance(configs, dict) else vars(configs)
            settings = {field.name: source[field.name] for field in fields(OrthoDualTowerConfig)
                        if field.name in source}
            if "pred_len" not in settings and "horizon" in source:
                settings["pred_len"] = source["horizon"]
        self.config = config = OrthoDualTowerConfig(**settings)
        self.norm_a = InstanceNormalizer(config.enc_in, config.norm_mode_a)
        self.norm_b = InstanceNormalizer(config.enc_in, config.norm_mode_b)
        self.tower_a = RoutedTemporalSpatialTower(config)
        self.tower_b = ComplementaryStructuralTower(config)
        shape = (1, 1, config.pred_len) if config.horizon_blend else ()
        self.blend_logit = nn.Parameter(torch.zeros(shape))

    def forward(self, history, *adapter_inputs, return_aux=None):
        config = self.config
        if history.ndim != 3 or history.shape[1:] != (config.seq_len, config.enc_in):
            raise ValueError("Expected [batch, seq_len, enc_in]")
        x = history.transpose(1, 2).contiguous().float()
        x_a, stats_a = self.norm_a(x)
        x_b, stats_b = self.norm_b(x)
        a, aux = self.tower_a(x_a)
        b = self.tower_b(x_b)
        anchored_b = self.tower_b.baseline is not None
        last = x[..., -1:]
        a = self.norm_a.restore(a, stats_a, anchor=(last, x_a[..., -1:]) if self.tower_a.persistence else None)
        b = self.norm_b.restore(b, stats_b, anchor=(last, x_b[..., -1:]) if anchored_b else None)
        if self.training and anchored_b and config.ewma_ridge:
            aux = aux + config.ewma_ridge * self.tower_b.temporal.weight.square().sum()
        output = torch.lerp(a, b, self.blend_logit.sigmoid())
        if self.training and config.p_solo > 0:
            draw = torch.rand((), device=x.device)
            output = torch.where(draw < config.p_solo, a,
                                 torch.where(draw < 2 * config.p_solo, b, output))
        prediction = output.transpose(1, 2).contiguous()
        if return_aux is None:
            return_aux = config.return_aux and not adapter_inputs
        return (prediction, aux) if return_aux else prediction
