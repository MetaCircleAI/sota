"""Channel-independent forecasting and sparse spatial mixing in pure PyTorch."""
import torch
from torch import nn
from torch.nn import functional as F


class RevIN(nn.Module):
    """Mean-centered, affine-free reversible normalization."""

    def __init__(self, mode="revin"):
        super().__init__()
        if mode not in ("revin", "damped_anchor"):
            raise ValueError(f"Unsupported normalization {mode}")
        self.anchor = nn.Parameter(torch.tensor(-2.)) if mode == "damped_anchor" else None

    def forward(self, x):
        variance, mean = torch.var_mean(x.float(), dim=-1, unbiased=False, keepdim=True)
        center = mean.detach()
        if self.anchor is not None:
            center = torch.lerp(center, x[..., -1:].detach().float(), self.anchor.sigmoid())
        scale = (variance.detach() + 1e-5).sqrt()
        return (x.float() - center) / scale, center, scale


class HorizonReadout(nn.Module):
    def __init__(self, width, horizon, dropout, progressive=False):
        super().__init__()
        self.linear = nn.Linear(width, horizon)
        self.dropout = nn.Dropout(dropout)
        self.progressive = progressive and dropout > 0
        self.register_buffer("probability", torch.linspace(dropout / 2, dropout, horizon))

    def forward(self, x):
        y = self.linear(x)
        if self.progressive:
            if self.training:
                keep = torch.rand(y.shape, device=y.device) >= self.probability
                y = y * (keep / (1 - self.probability)).to(y.dtype)
            return y
        return self.dropout(y)


class Forecast(nn.Module):
    def __init__(self, length, horizon, channels, norm="revin"):
        super().__init__()
        if min(length, horizon, channels) < 1:
            raise ValueError("Forecast dimensions must be positive")
        self.dimensions = length, channels
        self.norm = RevIN(norm)

    def forward(self, x):
        if x.ndim != 3 or x.shape[1:] != self.dimensions:
            raise ValueError(f"Expected [batch, {self.dimensions[0]}, {self.dimensions[1]}]")
        normalized, center, scale = self.norm(x.transpose(1, 2).contiguous())
        return (self.predict(normalized).float() * scale + center).transpose(1, 2).contiguous()


class PureCIRevINShrinkNet(Forecast):
    def __init__(self, length, horizon, channels, cfg):
        super().__init__(length, horizon, channels)
        width = cfg.get("d_model", 64)
        self.scales = tuple(sorted({length, max(1, length // 2), max(1, length // 4)}))
        self.projections = nn.ModuleList(nn.Linear(size, width) for size in self.scales)
        self.shrink = nn.Parameter(torch.zeros(len(self.scales), width))
        self.temporal = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width), nn.GELU(),
                                      nn.Dropout(cfg.get("dropout", .15)))
        self.readout = HorizonReadout(width, horizon, cfg.get("fc_dropout", .10), progressive=True)
        self.skip = nn.Linear(length, horizon) if cfg.get("raw_skip", True) else None
        self.conv = nn.Conv1d(1, 1, 5, padding=2) if cfg.get("conv", False) else None
        self.conv_gate = nn.Parameter(torch.tensor(-2.)) if self.conv is not None else None

    def predict(self, x):
        raw = x
        if self.conv is not None:
            x = x + self.conv_gate.sigmoid() * self.conv(x.reshape(-1, 1, x.size(-1))).reshape_as(x)
        hidden = sum(project(x[..., -size:]) * gate.sigmoid()
                     for size, project, gate in zip(self.scales, self.projections, self.shrink.unbind(0)))
        result = self.readout(self.temporal(hidden / len(self.scales)))
        return result if self.skip is None else result + self.skip(raw)


def spectrum(x, bins):
    with torch.amp.autocast(device_type=x.device.type, enabled=False):
        return torch.fft.rfft(x.float().contiguous(), norm="ortho")[..., :bins]


class SeasonalExpert(nn.Module):
    def __init__(self, length, width, size, bins):
        super().__init__()
        self.size, self.bins = size, bins
        self.register_buffer("window", torch.full((1, 1, size), 1. / size))
        self.trend = nn.Linear(length, width)
        self.seasonal = nn.Linear(2 * bins if bins else length, width)

    def forward(self, x):
        left = (self.size - 1) // 2
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            padded = F.pad(x.float().unsqueeze(1), (left, self.size - left - 1), mode="replicate")
            trend = F.conv1d(padded, self.window.float()).squeeze(1)
        seasonal = x - trend
        if self.bins:
            coefficients = spectrum(seasonal, self.bins)
            seasonal = torch.cat((coefficients.real, coefficients.imag), dim=-1)
        return F.gelu(self.trend(trend) + self.seasonal(seasonal))


class SparseChannelMix(nn.Module):
    """Top-k U @ V.T support, with at most rank query rows materialized at once."""

    def __init__(self, channels, width, rank, neighbors, spectral_bins=0):
        super().__init__()
        if not 1 <= rank <= 64 or not 1 <= neighbors <= 8:
            raise ValueError("Expected graph rank 1–64 and 1–8 neighbors")
        self.rank, self.neighbors = min(rank, channels), min(neighbors, channels)
        self.left = nn.Parameter(torch.empty(channels, self.rank))
        self.right = nn.Parameter(torch.empty(channels, self.rank))
        nn.init.normal_(self.left, std=self.rank ** -.5)
        nn.init.normal_(self.right, std=self.rank ** -.5)
        self.query = nn.Linear(spectral_bins, self.rank, bias=False) if spectral_bins else None
        self.key = nn.Linear(spectral_bins, self.rank, bias=False) if spectral_bins else None
        self.value = nn.Linear(width, width, bias=False)
        self.gate = nn.Parameter(torch.tensor(-2.))

    def forward(self, x, spectral=None):
        # Only the sparse selected edges participate in autograd.
        with torch.no_grad(), torch.amp.autocast(device_type=x.device.type, enabled=False):
            support = torch.cat([((block @ self.right.T).topk(self.neighbors, dim=-1).indices)
                                 for block in self.left.split(self.rank)], dim=0)
        columns = support.unbind(1)
        scores = [(self.left * self.right.index_select(0, index)).sum(-1) for index in columns]
        if self.query is not None:
            query = F.normalize(self.query(spectral).float(), dim=-1, eps=1e-5)
            key = F.normalize(self.key(spectral).float(), dim=-1, eps=1e-5)
            scores = [score + (query * key.index_select(1, index)).sum(-1)
                      for score, index in zip(scores, columns)]
        weights = torch.stack(scores, dim=-1).softmax(-1).to(x.dtype)
        values = self.value(x)
        message = sum(values.index_select(1, index) * weight.unsqueeze(-1)
                      for index, weight in zip(columns, weights.unbind(-1)))
        return x + self.gate.sigmoid() * message


class SparseSpectralGatedDUET(Forecast):
    def __init__(self, length, horizon, channels, cfg):
        super().__init__(length, horizon, channels)
        count, self.k = cfg.get("num_experts", 3), cfg.get("k", 2)
        if not 2 <= count <= 5 or not 2 <= self.k <= min(count, 3):
            raise ValueError("Expected 2–5 experts and top-k of 2 or 3")
        width = cfg.get("d_model", 64)
        self.bins = min(cfg.get("spectral_bins", 12), length // 2 + 1)
        self.noisy = cfg.get("noisy", True)
        router_width = min(length, 16) + self.bins
        self.router = nn.Linear(router_width, count)
        self.noise = nn.Linear(router_width, count) if self.noisy else None
        if self.noise is not None:
            nn.init.zeros_(self.noise.weight)
            nn.init.constant_(self.noise.bias, -2.)
        self.recent = min(length, 16)
        self.experts = nn.ModuleList(SeasonalExpert(length, width, min(length, size),
                                                   self.bins if i % 2 else 0)
                                     for i, size in enumerate((3, 7, 15, 25, 49)[:count]))
        self.mix = None if cfg.get("ci_only", True) else SparseChannelMix(
            channels, width, cfg.get("rank", 8), cfg.get("neighbors", 3), self.bins)
        self.dropout = nn.Dropout(cfg.get("dropout", .2))
        self.readout = HorizonReadout(width, horizon, cfg.get("fc_dropout", .10))
        self.aux_loss = None

    def get_aux_loss(self):
        return self.aux_loss

    def predict(self, x):
        batch, channels, length = x.shape
        series = x.reshape(-1, length)
        features = spectrum(series, self.bins).abs().log1p()
        router_input = torch.cat((series[:, -self.recent:], features), -1)
        clean = self.router(router_input).float()
        logits = clean
        if self.training and self.noise is not None:
            deviation = F.softplus(self.noise(router_input).float()) + 1e-3
            logits = clean + torch.randn_like(clean) * deviation
        cutoff, order = logits.topk(min(self.k + 1, len(self.experts)), dim=-1)
        weights = cutoff[:, :self.k].softmax(dim=-1)
        indices = order[:, :self.k]
        hidden = series.new_zeros(series.size(0), self.readout.linear.in_features)
        importance, load = [], []
        for expert_id, expert in enumerate(self.experts):
            token, slot = (indices == expert_id).nonzero(as_tuple=True)
            selected_weights = weights[token, slot]
            if token.numel():
                value = expert(series.index_select(0, token)).float() * selected_weights[:, None]
                hidden = hidden.index_add(0, token, value)
            importance.append(selected_weights.sum())
            load.append((indices == expert_id).float().mean() * self.k)
        importance = torch.stack(importance)
        load = torch.stack(load)
        if self.training and self.noise is not None and self.k < len(self.experts):
            active = logits >= cutoff[:, self.k - 1:self.k]
            threshold = torch.where(active, cutoff[:, self.k:self.k + 1], cutoff[:, self.k - 1:self.k])
            load = (0.5 * (1 + torch.erf((clean - threshold) / (deviation * 2 ** .5)))).mean(0)
        self.aux_loss = sum(v.var(unbiased=False) / (v.mean().square() + 1e-8)
                            for v in (importance, load)) if self.training else clean.new_zeros(())
        hidden = hidden.reshape(batch, channels, -1)
        if self.mix is not None:
            hidden = self.mix(hidden, features.reshape(batch, channels, self.bins))
        return self.readout(self.dropout(hidden))


CUSTOM_FAMILIES = {
    "PureCIRevINShrinkNet": PureCIRevINShrinkNet,
    "SparseSpectralGatedDUET": SparseSpectralGatedDUET,
}
