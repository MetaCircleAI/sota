"""Nonstationary OU mean-reversion, star channel mixers, and Mahalanobis attention models."""
from __future__ import annotations

import math
import torch
from torch import nn
from torch.nn import functional as F


def _moving_avg(x: torch.Tensor, kernel: int) -> torch.Tensor:
    k = min(max(1, kernel), x.size(-1))
    if k == 1:
        return x
    left = (k - 1) // 2
    right = k - 1 - left
    padded = torch.cat(
        (x[..., :1].expand(*x.shape[:-1], left), x, x[..., -1:].expand(*x.shape[:-1], right)),
        dim=-1,
    )
    return F.avg_pool1d(padded.float(), k, stride=1)


class _RevIN(nn.Module):
    def __init__(self, channels: int, affine: bool = True, eps: float = 1e-5):
        super().__init__()
        self.channels = channels
        self.affine = affine
        self.eps = eps
        if affine:
            self.weight = nn.Parameter(torch.ones(1, channels, 1))
            self.bias = nn.Parameter(torch.zeros(1, channels, 1))
        else:
            self.register_parameter("weight", None)
            self.register_parameter("bias", None)

    def norm(self, raw: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # raw: [B, C, L]
        var, mu = torch.var_mean(raw.detach(), dim=-1, unbiased=False, keepdim=True)
        std = (var + self.eps).sqrt()
        z = (raw - mu) / std
        if self.affine:
            z = z * self.weight + self.bias
        return z, mu, std

    def denorm(self, z: torch.Tensor, mu: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
        if self.affine:
            z = (z - self.bias) / (self.weight.abs().clamp_min(1e-4) * self.weight.sign().where(self.weight != 0, torch.ones_like(self.weight)))
        return mu + z * std


class ExactOUMeanReversionMixer(nn.Module):
    """Exact Ornstein-Uhlenbeck mean-reversion anchor exp(-kappa*h)*x_last + (1-exp(-kappa*h))*mu_win
    plus zero-initialized RevIN Star-Aggregate cross-channel basket residual."""

    def __init__(self, length: int, horizon: int, channels: int, cfg: dict):
        super().__init__()
        self.length, self.horizon, self.channels = length, horizon, channels
        d_model = int(cfg.get("d_model", 64))
        drop = float(cfg.get("dropout", 0.35))
        kappa_init = float(cfg.get("kappa_init", 0.0))
        self.log_kappa = nn.Parameter(torch.full((1, channels, 1), kappa_init))
        self.eq_shift = nn.Parameter(torch.zeros(1, channels, 1))
        self.register_buffer("time_grid", torch.arange(1, horizon + 1, dtype=torch.float32) / float(horizon))

        self.temp_enc = nn.Sequential(
            nn.Linear(length, d_model),
            nn.GELU(),
            nn.Dropout(drop),
        )
        self.star_score = nn.Linear(d_model, 1)
        self.star_fuse = nn.Sequential(
            nn.Linear(2 * d_model, d_model),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(d_model, horizon),
        )
        nn.init.zeros_(self.star_fuse[-1].weight)
        nn.init.zeros_(self.star_fuse[-1].bias)
        self.ci_lin = nn.Linear(length, horizon, bias=False)
        nn.init.zeros_(self.ci_lin.weight)
        self.res_gate = nn.Parameter(torch.tensor(-1.0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        raw = x.transpose(1, 2).contiguous().float()  # [B, C, L]
        var, mu = torch.var_mean(raw.detach(), dim=-1, unbiased=False, keepdim=True)
        std = (var + 1e-5).sqrt()
        z = (raw - mu) / std
        z_last = z[..., -1:]  # [B, C, 1]

        kappa = F.softplus(self.log_kappa.float())
        decay = torch.exp(-kappa * self.time_grid)  # [1, C, H]
        ou_z = decay * z_last + (1.0 - decay) * self.eq_shift.float()

        h = self.temp_enc(z)  # [B, C, D]
        if self.channels > 1:
            attn = self.star_score(h).softmax(dim=1)  # [B, C, 1]
            core = (attn * h).sum(dim=1, keepdim=True).expand_as(h)
        else:
            core = h
        cross_res = self.star_fuse(torch.cat((h, core), dim=-1))
        ci_res = self.ci_lin(z)
        out_z = ou_z + self.res_gate.sigmoid() * (cross_res + ci_res)
        return (mu + out_z * std).transpose(1, 2).contiguous()


class RevINStarChannelMixer(nn.Module):
    """Pure RevIN(affine=True) SOFTS-style Star Aggregate-Redistribute cross-channel mixer.
    Zero x_last anchor: designed for long-horizon mean-reverting FX & coupled multivariate regimes."""

    def __init__(self, length: int, horizon: int, channels: int, cfg: dict):
        super().__init__()
        self.length, self.horizon, self.channels = length, horizon, channels
        d_model = int(cfg.get("d_model", 64))
        drop = float(cfg.get("dropout", 0.35))
        fc_drop = float(cfg.get("fc_dropout", 0.15))
        n_layers = int(cfg.get("n_layers", 2))
        self.revin = _RevIN(channels, affine=bool(cfg.get("affine", True)))
        self.in_proj = nn.Sequential(nn.Linear(length, d_model), nn.GELU(), nn.Dropout(drop))
        self.scores = nn.ModuleList([nn.Linear(d_model, 1) for _ in range(n_layers)])
        self.fusers = nn.ModuleList([
            nn.Sequential(
                nn.Linear(2 * d_model, d_model),
                nn.GELU(),
                nn.Dropout(drop),
                nn.Linear(d_model, d_model),
                nn.Dropout(drop),
            )
            for _ in range(n_layers)
        ])
        self.norms = nn.ModuleList([nn.LayerNorm(d_model) for _ in range(n_layers)])
        self.head = nn.Sequential(nn.Dropout(fc_drop), nn.Linear(d_model, horizon))
        self.lin_skip = nn.Linear(length, horizon, bias=False)
        nn.init.normal_(self.lin_skip.weight, mean=0.0, std=0.01)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        raw = x.transpose(1, 2).contiguous().float()
        z, mu, std = self.revin.norm(raw)
        h = self.in_proj(z)
        for score, fuser, norm in zip(self.scores, self.fusers, self.norms):
            if self.channels > 1:
                w = score(h).softmax(dim=1)
                core = (w * h).sum(dim=1, keepdim=True).expand_as(h)
            else:
                core = h
            h = norm(h + fuser(torch.cat((h, core), dim=-1)))
        out_z = self.head(h) + self.lin_skip(z)
        return self.revin.denorm(out_z, mu, std).transpose(1, 2).contiguous()


class ScaleEquivariantOUDriftNet(nn.Module):
    """Strictly shift- and scale-equivariant multi-window closed-form OLS trend + OU mean-reversion
    + cross-channel residual. Fixes additive persistence breakdown on exponentially trending equities."""

    def __init__(self, length: int, horizon: int, channels: int, cfg: dict):
        super().__init__()
        self.length, self.horizon, self.channels = length, horizon, channels
        self.log_kappa = nn.Parameter(torch.full((1, channels, 1), -1.5))
        self.drift_coeff = nn.Parameter(torch.full((1, channels, 1), 0.15))
        self.log_tau = nn.Parameter(torch.full((1, channels, 1), 2.5))
        self.register_buffer("steps", torch.arange(1, horizon + 1, dtype=torch.float32))
        self.register_buffer("time_grid", torch.arange(1, horizon + 1, dtype=torch.float32) / float(horizon))

        raw_wins = [w for w in (6, 12, 24, 48, length) if 2 <= w <= length]
        wins = sorted(set(raw_wins))
        self.n_wins = len(wins)
        for idx, w in enumerate(wins):
            t = torch.arange(w, dtype=torch.float32)
            t = t - t.mean()
            vec = torch.zeros(length, dtype=torch.float32)
            vec[length - w :] = t / (t.square().sum().clamp_min(1e-6))
            self.register_buffer(f"ols_w_{idx}", vec)
        self.win_logits = nn.Parameter(torch.zeros(self.n_wins))

        d_model = int(cfg.get("d_model", 32))
        drop = float(cfg.get("dropout", 0.30))
        self.ci_lin = nn.Linear(length, horizon, bias=False)
        nn.init.zeros_(self.ci_lin.weight)
        self.chan_enc = nn.Sequential(nn.Linear(length, d_model), nn.GELU(), nn.Dropout(drop))
        self.chan_score = nn.Linear(d_model, 1)
        self.chan_head = nn.Sequential(
            nn.Linear(2 * d_model, d_model),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(d_model, horizon),
        )
        nn.init.zeros_(self.chan_head[-1].weight)
        nn.init.zeros_(self.chan_head[-1].bias)
        self.res_drop = nn.Dropout(drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        raw = x.transpose(1, 2).contiguous().float()  # [B, C, L]
        var, mu = torch.var_mean(raw.detach(), dim=-1, unbiased=False, keepdim=True)
        std = (var + 1e-5).sqrt()
        z = (raw - mu) / std
        z_last = z[..., -1:]

        kappa = F.softplus(self.log_kappa.float())
        ou_z = torch.exp(-kappa * self.time_grid) * z_last

        # Multi-window exact OLS slope in standardized space (scales automatically with local std!)
        slopes = []
        for idx in range(self.n_wins):
            wvec = getattr(self, f"ols_w_{idx}")
            slopes.append((z * wvec).sum(dim=-1, keepdim=True))
        sw = self.win_logits.float().softmax(dim=0)
        slope = sum(sw[i] * slopes[i] for i in range(self.n_wins))

        tau = F.softplus(self.log_tau.float()).clamp_min(2.0)
        damped_h = -tau * torch.expm1(-self.steps / tau)  # [1, C, H]
        drift_z = 0.5 * torch.tanh(self.drift_coeff.float()) * slope * damped_h

        h = self.chan_enc(z)
        if self.channels > 1:
            attn = self.chan_score(h).softmax(dim=1)
            core = (attn * h).sum(dim=1, keepdim=True).expand_as(h)
        else:
            core = h
        res_z = self.res_drop(self.ci_lin(z - z_last)) + self.chan_head(torch.cat((h, core), dim=-1))
        out_z = ou_z + drift_z + res_z
        return (mu + out_z * std).transpose(1, 2).contiguous()


class RevINInvertedMahalanobisFormer(nn.Module):
    """Low-variance RevIN + multi-scale (decomp + rFFT) + spectral-cosine biased Channel Transformer.
    Distills DUET's cross-channel RevIN strength on Exchange/ILI without noisy sparse MoE routing."""

    def __init__(self, length: int, horizon: int, channels: int, cfg: dict):
        super().__init__()
        self.length, self.horizon, self.channels = length, horizon, channels
        d_model = int(cfg.get("d_model", 64))
        n_heads = int(cfg.get("n_heads", 4))
        drop = float(cfg.get("dropout", 0.35))
        fc_drop = float(cfg.get("fc_dropout", 0.15))
        self.moving_avg = min(int(cfg.get("moving_avg", 25)), max(3, length // 2))
        if self.moving_avg % 2 == 0:
            self.moving_avg = max(1, self.moving_avg - 1)
        self.bins = min(length // 2 + 1, int(cfg.get("spectral_bins", 24)))
        self.revin = _RevIN(channels, affine=True)

        self.trend_proj = nn.Linear(length, d_model)
        self.seas_proj = nn.Linear(length, d_model)
        self.spec_proj = nn.Linear(2 * self.bins, d_model)
        self.in_norm = nn.LayerNorm(d_model)
        self.in_drop = nn.Dropout(drop)

        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.attn_drop = nn.Dropout(drop)
        self.bias_scale = nn.Parameter(torch.tensor(0.5))
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, 2 * d_model),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(2 * d_model, d_model),
            nn.Dropout(drop),
        )
        self.head = nn.Sequential(nn.Dropout(fc_drop), nn.Linear(d_model, horizon))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        raw = x.transpose(1, 2).contiguous().float()  # [B, C, L]
        z, mu, std = self.revin.norm(raw)
        trend = _moving_avg(z, self.moving_avg)
        seas = z - trend
        with torch.amp.autocast(device_type=z.device.type, enabled=False):
            sp = torch.fft.rfft(z.float().contiguous(), norm="ortho")[..., : self.bins]
            sp_feat = torch.cat((sp.real, sp.imag), dim=-1)
            sp_unit = F.normalize(sp_feat, dim=-1, eps=1e-6)
            chan_sim = torch.matmul(sp_unit, sp_unit.transpose(-1, -2))  # [B, C, C]

        h = self.in_drop(self.in_norm(self.trend_proj(trend) + self.seas_proj(seas) + self.spec_proj(sp_feat)))
        if self.channels > 1:
            qn = self.norm1(h)
            B, C, D = qn.shape
            q, k, v = self.qkv(qn).chunk(3, dim=-1)
            q = q.view(B, C, self.n_heads, self.d_head).transpose(1, 2)
            k = k.view(B, C, self.n_heads, self.d_head).transpose(1, 2)
            v = v.view(B, C, self.n_heads, self.d_head).transpose(1, 2)
            logits = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(self.d_head)
            logits = logits + self.bias_scale.float() * chan_sim.unsqueeze(1)
            attn = self.attn_drop(logits.softmax(dim=-1))
            ctx = torch.matmul(attn, v).transpose(1, 2).contiguous().view(B, C, D)
            h = h + self.out_proj(ctx)
        h = h + self.ffn(self.norm2(h))
        out_z = self.head(h)
        return self.revin.denorm(out_z, mu, std).transpose(1, 2).contiguous()


class MultiScaleCycleRevINNet(nn.Module):
    """3-way horizon-adaptive anchor {x_last, seasonal_lag_P, window_mean} + cross-channel spectral residual.
    Strictly generalizes Wave 1B's ILI 4/4 winner AnnualPhaseHarmonicShrinkNet to mean-reverting FX."""

    def __init__(self, length: int, horizon: int, channels: int, cfg: dict):
        super().__init__()
        self.length, self.horizon, self.channels = length, horizon, channels
        self.period = min(max(1, int(cfg.get("period", 5))), length)
        h_idx = torch.arange(horizon)
        self.register_buffer("phase_idx1", length - self.period + (h_idx % self.period))
        self.has_two = length >= 2 * self.period
        if self.has_two:
            self.register_buffer("phase_idx2", length - 2 * self.period + (h_idx % self.period))
        self.two_cycle_blend = nn.Parameter(torch.tensor(-0.5))

        # 3-way per-horizon logits: [last, seasonal, mean(0)]
        init_logits = torch.zeros(3, horizon)
        if self.period >= 24:
            init_logits[1] = 1.0  # seasonal prior for annual/weekly cycles like ILI (P=52)
        else:
            init_logits[0] = 0.5  # local persistence + mean reversion blend for daily financial series
            init_logits[2] = 0.5
        self.anchor_logits = nn.Parameter(init_logits)

        self.bins = min(length // 2 + 1, int(cfg.get("spectral_bins", 20)))
        width = int(cfg.get("width", 32))
        drop = float(cfg.get("dropout", 0.40))
        self.spec_enc = nn.Sequential(nn.Linear(2 * self.bins, width), nn.GELU(), nn.Dropout(drop))
        self.chan_score = nn.Linear(width, 1)
        self.spec_head = nn.Sequential(
            nn.Linear(2 * width, width),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(width, horizon),
        )
        nn.init.zeros_(self.spec_head[-1].weight)
        nn.init.zeros_(self.spec_head[-1].bias)
        self.lin_res = nn.Linear(length, horizon, bias=False)
        nn.init.zeros_(self.lin_res.weight)
        self.res_gate = nn.Parameter(torch.tensor(-1.2))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        raw = x.transpose(1, 2).contiguous().float()
        var, mu = torch.var_mean(raw.detach(), dim=-1, unbiased=False, keepdim=True)
        std = (var + 1e-5).sqrt()
        z = (raw - mu) / std

        last = z[..., -1:].expand(-1, -1, self.horizon)
        p1 = z.index_select(-1, self.phase_idx1)
        if self.has_two:
            p2 = z.index_select(-1, self.phase_idx2)
            seas = torch.lerp(p1, p2, self.two_cycle_blend.sigmoid())
        else:
            seas = p1
        w = self.anchor_logits.float().softmax(dim=0)  # [3, H]
        anchor = w[0] * last + w[1] * seas  # w[2] * 0 (window mean)

        with torch.amp.autocast(device_type=z.device.type, enabled=False):
            sp = torch.fft.rfft(z.float().contiguous(), norm="ortho")[..., : self.bins]
            sp_feat = torch.cat((sp.real, sp.imag), dim=-1)
        sh = self.spec_enc(sp_feat)
        if self.channels > 1:
            ca = self.chan_score(sh).softmax(dim=1)
            core = (ca * sh).sum(dim=1, keepdim=True).expand_as(sh)
        else:
            core = sh
        res = self.spec_head(torch.cat((sh, core), dim=-1)) + self.lin_res(z)
        out_z = anchor + self.res_gate.sigmoid() * res
        return (mu + out_z * std).transpose(1, 2).contiguous()


NONSTAT_STAR_FAMILIES = {
    "ExactOUMeanReversionMixer": ExactOUMeanReversionMixer,
    "RevINStarChannelMixer": RevINStarChannelMixer,
    "ScaleEquivariantOUDriftNet": ScaleEquivariantOUDriftNet,
    "RevINInvertedMahalanobisFormer": RevINInvertedMahalanobisFormer,
    "MultiScaleCycleRevINNet": MultiScaleCycleRevINNet,
}
