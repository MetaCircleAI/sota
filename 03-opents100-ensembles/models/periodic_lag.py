"""Periodic lag multi-star, periodic graph attention, and hurdle-masked traffic models."""
from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F


class _PhaseAlignedRevIN(nn.Module):
    def __init__(self, channels: int, affine: bool = True, eps: float = 1e-5):
        super().__init__()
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
            denom = self.weight.abs().clamp_min(1e-4) * self.weight.sign().where(
                self.weight != 0, torch.ones_like(self.weight)
            )
            z = (z - self.bias) / denom
        return mu + z * std


class PeriodicLagMultiStarNet(nn.Module):
    """Exact causal diurnal + same-weekday lag anchor + M-core SOFTS Star cross-channel mixer.

    When L is an integer multiple of period P (or weekly cycle 7*P), RevIN statistics average out
    diurnal (and weekly) phase shifts. Each future offset t in [0, H-1] gathers exact causal copies
    at:
      - Daily copies:        L - d*P     + (t % P)     for d = 1..min(L//P, max_days)
      - Same-weekday copies: L - w*(7*P) + (t % (7*P)) for w = 1..min(L//(7*P), max_weeks)
    over a learnable small depthwise smoothing kernel (absorbs 5-15 min rush-hour timing jitter),
    combined via learnable global + per-channel + horizon-conditioned softmax weights, plus an
    O(C * M * d) Multi-Core Star Aggregate-Redistribute nonlinear cross-channel residual and a
    recent-window autoregressive linear residual (capturing live congestion / weather fronts).
    """

    def __init__(self, length: int, horizon: int, channels: int, cfg: dict):
        super().__init__()
        self.length = int(length)
        self.horizon = int(horizon)
        self.channels = int(channels)
        period = max(1, int(cfg.get("period", 24)))
        week = 7 * period
        max_days = int(cfg.get("max_days", 7))
        max_weeks = int(cfg.get("max_weeks", 4))
        d_model = int(cfg.get("d_model", 96))
        n_cores = int(cfg.get("n_cores", 4))
        n_layers = int(cfg.get("n_layers", 2))
        drop = float(cfg.get("dropout", 0.20))
        fc_drop = float(cfg.get("fc_dropout", 0.10))
        rank = int(cfg.get("rank", 64))
        local_len = min(self.length, int(cfg.get("local_len", min(period, 192))))

        self.revin = _PhaseAlignedRevIN(channels, affine=bool(cfg.get("affine", True)))

        # Build exact strictly-in-bounds causal lag slice specs (start, span) — avoids slow scatter-add backward!
        # For span S in {P, 7*P}, slicing z_bank[..., start : start + S], repeating to >= H, and taking [:H]
        # yields exact z_bank[..., start + (t % S)] for every t in [0, H-1].
        t = torch.arange(self.horizon, dtype=torch.long)
        lag_specs: list[tuple[int, int]] = []
        lag_indices: list[torch.Tensor] = []
        init_logits: list[float] = []
        n_days = min(self.length // period, max_days)
        for d in range(1, n_days + 1):
            start = self.length - d * period
            idx = start + (t % period)
            lag_specs.append((start, period))
            lag_indices.append(idx)
            init_logits.append(0.4 if d == 1 else 0.0)
        n_weeks = min(self.length // week, max_weeks)
        for w in range(1, n_weeks + 1):
            start = self.length - w * week
            idx = start + (t % week)
            if not any(torch.equal(idx, prev) for prev in lag_indices):
                lag_specs.append((start, week))
                lag_indices.append(idx)
                init_logits.append(0.8 if w == 1 else 0.4)
        if not lag_specs:
            lag_specs.append((self.length - 1, 1))
            lag_indices.append(torch.full((self.horizon,), self.length - 1, dtype=torch.long))
            init_logits.append(0.0)

        self.lag_specs = lag_specs
        self.n_lags = len(lag_specs)
        self.register_buffer("lag_idx", torch.stack(lag_indices, dim=0))  # [K, H] kept for inspection/audit

        # Shared 5-tap phase-jitter smoother logits (softmax ~= [0.05, 0.21, 0.47, 0.21, 0.05])
        self.smooth_k = nn.Parameter(torch.tensor([[[-2.3, -0.9, 0.0, -0.9, -2.3]]], dtype=torch.float32))
        self.smooth_mix = nn.Parameter(torch.tensor(0.0))  # sigmoid(0)=0.5 blend raw & smoothed

        # Learnable lag combination weights (global + per-channel + smooth horizon modulation)
        self.lag_global = nn.Parameter(torch.tensor(init_logits, dtype=torch.float32).view(1, 1, self.n_lags, 1))
        self.lag_chan = nn.Parameter(torch.zeros(1, channels, self.n_lags, 1))
        h_basis_r = min(16, max(4, self.horizon // 16))
        grid = torch.linspace(-1.0, 1.0, self.horizon, dtype=torch.float32)
        freqs = torch.arange(1, h_basis_r + 1, dtype=torch.float32)[:, None]
        self.register_buffer("h_basis", torch.cos(freqs * grid[None, :] * 3.14159265))  # [R_h, H]
        self.lag_h_coef = nn.Parameter(torch.zeros(self.n_lags, h_basis_r))
        self.anchor_damp = nn.Parameter(torch.full((1, channels, 1), 1.7))  # sigmoid(1.7) ~= 0.85

        # Multi-core (M-cluster) SOFTS Star Aggregate-Redistribute cross-channel mixer: O(C * M * d)
        self.n_cores = n_cores
        self.in_proj = nn.Sequential(nn.Linear(self.length, d_model), nn.GELU(), nn.Dropout(drop))
        self.core_scores = nn.ModuleList([nn.Linear(d_model, n_cores) for _ in range(n_layers)])
        self.core_query = nn.ModuleList([nn.Linear(d_model, n_cores) for _ in range(n_layers)])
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
        self.star_head = nn.Sequential(nn.Dropout(fc_drop), nn.Linear(d_model, self.horizon))
        nn.init.zeros_(self.star_head[-1].weight)
        nn.init.zeros_(self.star_head[-1].bias)

        # Low-rank global temporal residual + recent local autoregressive skip
        self.lr_down = nn.Linear(self.length, rank, bias=False)
        self.lr_up = nn.Linear(rank, self.horizon, bias=False)
        nn.init.normal_(self.lr_down.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.lr_up.weight)

        self.local_len = local_len
        self.local_lin = nn.Linear(local_len, self.horizon, bias=False)
        nn.init.zeros_(self.local_lin.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        raw = x.transpose(1, 2).contiguous().float()  # [B, C, L]
        z, mu, std = self.revin.norm(raw)
        B, C, L = z.shape

        # 1) Exact causal diurnal + weekly lag anchor with soft 5-tap jitter smoother (no conv1d overhead)
        kw = self.smooth_k.view(5).softmax(dim=0)
        zp = torch.cat((z[..., :1], z[..., :1], z, z[..., -1:], z[..., -1:]), dim=-1)
        z_sm = (
            kw[0] * zp[..., :-4]
            + kw[1] * zp[..., 1:-3]
            + kw[2] * zp[..., 2:-2]
            + kw[3] * zp[..., 3:-1]
            + kw[4] * zp[..., 4:]
        )
        alpha = self.smooth_mix.sigmoid()
        z_bank = (1.0 - alpha) * z + alpha * z_sm  # [B, C, L]

        # Contiguous slice + tile weighted accumulation (avoids materializing [B, C, K, H]!)
        H = self.horizon
        h_mod = (self.lag_h_coef @ self.h_basis).view(1, 1, self.n_lags, H)
        w_lag = (self.lag_global + self.lag_chan + h_mod).softmax(dim=2)
        acc = torch.zeros((B, C, H), dtype=z_bank.dtype, device=z_bank.device)
        for k, (start, span) in enumerate(self.lag_specs):
            seg = z_bank[..., start : start + span]
            copy_k = seg[..., :H] if span >= H else seg.repeat(1, 1, (H + span - 1) // span)[..., :H]
            acc = acc + w_lag[:, :, k, :] * copy_k
        anchor = self.anchor_damp.sigmoid() * acc  # [B, C, H]

        # 2) Multi-core Star Aggregate-Redistribute cross-channel residual
        h = self.in_proj(z)  # [B, C, D]
        for s_proj, q_proj, fuser, norm in zip(self.core_scores, self.core_query, self.fusers, self.norms):
            if C > 1:
                assign = s_proj(h).softmax(dim=1)  # [B, C, M]
                cores = torch.einsum("bcm,bcd->bmd", assign, h)  # [B, M, D]
                read = q_proj(h).softmax(dim=-1)  # [B, C, M]
                ctx = torch.einsum("bcm,bmd->bcd", read, cores)  # [B, C, D]
            else:
                ctx = h
            h = norm(h + fuser(torch.cat((h, ctx), dim=-1)))
        res_star = self.star_head(h)

        # 3) Low-rank global temporal residual + recent live AR skip
        res_lr = self.lr_up(self.lr_down(z))
        res_loc = self.local_lin(z[..., -self.local_len:])

        out_z = anchor + res_star + res_lr + res_loc
        return self.revin.denorm(out_z, mu, std).transpose(1, 2).contiguous()


class _Norm(nn.Module):
    def __init__(self, channels: int, mode: str = "revin", affine: bool = True, eps: float = 1e-5):
        super().__init__()
        self.mode = mode
        self.eps = eps
        self.affine = affine and mode != "none"
        if self.affine:
            self.weight = nn.Parameter(torch.ones(1, channels, 1))
            self.bias = nn.Parameter(torch.zeros(1, channels, 1))
        else:
            self.register_parameter("weight", None)
            self.register_parameter("bias", None)

    def norm(self, raw: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        if self.mode == "none":
            return raw, None, None
        if self.mode == "center":
            mu = raw.detach().mean(dim=-1, keepdim=True)
            z = raw - mu
            if self.affine:
                z = z * self.weight + self.bias
            return z, mu, None
        var, mu = torch.var_mean(raw.detach(), dim=-1, unbiased=False, keepdim=True)
        std = (var + self.eps).sqrt()
        z = (raw - mu) / std
        if self.affine:
            z = z * self.weight + self.bias
        return z, mu, std

    def denorm(self, z: torch.Tensor, mu: torch.Tensor | None, std: torch.Tensor | None) -> torch.Tensor:
        if self.mode == "none":
            return z
        if self.affine:
            denom = self.weight.abs().clamp_min(1e-4) * self.weight.sign().where(
                self.weight != 0, torch.ones_like(self.weight)
            )
            z = (z - self.bias) / denom
        if self.mode == "center":
            return z + mu
        return mu + z * std


def _build_lag_specs(length: int, horizon: int, period: int, max_days: int, max_weeks: int):
    t = torch.arange(horizon, dtype=torch.long)
    week = 7 * period
    lag_specs: list[tuple[int, int]] = []
    lag_indices: list[torch.Tensor] = []
    init_logits: list[float] = []

    n_days = min(length // period, max_days)
    for d in range(1, n_days + 1):
        start = length - d * period
        idx = start + (t % period)
        lag_specs.append((start, period))
        lag_indices.append(idx)
        init_logits.append(0.35 if d == 1 else -0.1)

    n_weeks = min(length // week, max_weeks)
    for w in range(1, n_weeks + 1):
        start = length - w * week
        idx = start + (t % week)
        dup_i = next((j for j, prev in enumerate(lag_indices) if torch.equal(idx, prev)), None)
        wk_logit = 1.0 if w == 1 else 0.85 if w == 2 else 0.55
        if dup_i is not None:
            init_logits[dup_i] = max(init_logits[dup_i], wk_logit)
        else:
            lag_specs.append((start, week))
            lag_indices.append(idx)
            init_logits.append(wk_logit)

    if not lag_specs:
        lag_specs.append((length - 1, 1))
        lag_indices.append(torch.full((horizon,), length - 1, dtype=torch.long))
        init_logits.append(0.0)
    return lag_specs, init_logits


class _CausalLagBank(nn.Module):
    """Exact contiguous-slice daily + multi-week lag anchor with soft 5-tap phase-jitter smoothing."""

    def __init__(self, length: int, horizon: int, channels: int, period: int, max_days: int = 7, max_weeks: int = 6):
        super().__init__()
        self.horizon = horizon
        self.lag_specs, init_logits = _build_lag_specs(length, horizon, period, max_days, max_weeks)
        self.n_lags = len(self.lag_specs)
        self.smooth_k = nn.Parameter(torch.tensor([-2.3, -0.9, 0.0, -0.9, -2.3], dtype=torch.float32))
        self.smooth_mix = nn.Parameter(torch.tensor(0.0))
        self.lag_global = nn.Parameter(torch.tensor(init_logits, dtype=torch.float32).view(1, 1, self.n_lags, 1))
        self.lag_chan = nn.Parameter(torch.zeros(1, channels, self.n_lags, 1))
        h_r = min(16, max(4, horizon // 16))
        grid = torch.linspace(-1.0, 1.0, horizon, dtype=torch.float32)
        freqs = torch.arange(1, h_r + 1, dtype=torch.float32)[:, None]
        self.register_buffer("h_basis", torch.cos(freqs * grid[None, :] * math.pi))
        self.lag_h_coef = nn.Parameter(torch.zeros(self.n_lags, h_r))
        self.anchor_damp = nn.Parameter(torch.full((1, channels, 1), 2.0))  # sigmoid(2.0) ~= 0.88

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        B, C, _ = z.shape
        kw = self.smooth_k.softmax(dim=0)
        zp = torch.cat((z[..., :1], z[..., :1], z, z[..., -1:], z[..., -1:]), dim=-1)
        z_sm = (
            kw[0] * zp[..., :-4]
            + kw[1] * zp[..., 1:-3]
            + kw[2] * zp[..., 2:-2]
            + kw[3] * zp[..., 3:-1]
            + kw[4] * zp[..., 4:]
        )
        alpha = self.smooth_mix.sigmoid()
        zb = (1.0 - alpha) * z + alpha * z_sm
        H = self.horizon
        h_mod = (self.lag_h_coef @ self.h_basis).view(1, 1, self.n_lags, H)
        w_lag = (self.lag_global + self.lag_chan + h_mod).softmax(dim=2)
        acc = torch.zeros((B, C, H), dtype=zb.dtype, device=zb.device)
        for k, (start, span) in enumerate(self.lag_specs):
            seg = zb[..., start : start + span]
            copy_k = seg[..., :H] if span >= H else seg.repeat(1, 1, (H + span - 1) // span)[..., :H]
            acc = acc + w_lag[:, :, k, :] * copy_k
        return self.anchor_damp.sigmoid() * acc


class _GraphAttnBlock(nn.Module):
    """Pre-norm Multi-Head Inverted Cross-Sensor Attention with low-rank static topology bias."""

    def __init__(self, d_model: int, heads: int, dropout: float):
        super().__init__()
        self.heads = heads
        self.hd = d_model // heads
        self.n1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(dropout)
        self.n2 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, 2 * d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(2 * d_model, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor, topo_bias: torch.Tensor | None) -> torch.Tensor:
        # x: [B, C, D], topo_bias: [1, H_attn, C, C]
        B, C, D = x.shape
        h = self.n1(x)
        qkv = self.qkv(h).view(B, C, 3, self.heads, self.hd).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        # Explicit matmul attention for 100% CUDA deterministic fp32 backward safety with attn bias
        scale = 1.0 / math.sqrt(self.hd)
        scores = torch.matmul(q, k.transpose(-2, -1)) * scale
        if topo_bias is not None:
            scores = scores + topo_bias
        attn = self.drop(scores.softmax(dim=-1))
        out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(B, C, D)
        x = x + self.drop(self.proj(out))
        x = x + self.ff(self.n2(x))
        return x


class PeriodicLagGraphFormerNet(nn.Module):
    """Exact causal multi-week periodic anchor + deseasonalized live-anomaly Inverted Graph Transformer."""

    def __init__(self, length: int, horizon: int, channels: int, cfg: dict):
        super().__init__()
        self.length = int(length)
        self.horizon = int(horizon)
        self.channels = int(channels)
        period = max(1, int(cfg.get("period", 24)))
        norm_mode = str(cfg.get("norm_mode", "revin"))
        d_model = int(cfg.get("d_model", 128 if channels <= 400 else 64))
        heads = int(cfg.get("heads", 4))
        n_layers = int(cfg.get("n_layers", 2))
        topo_rank = int(cfg.get("topo_rank", 16))
        drop = float(cfg.get("dropout", 0.20))
        fc_drop = float(cfg.get("fc_dropout", 0.10))
        rank = int(cfg.get("rank", 64))

        self.norm = _Norm(channels, mode=norm_mode, affine=bool(cfg.get("affine", True)))
        self.lag_bank = _CausalLagBank(
            self.length, self.horizon, channels, period,
            max_days=int(cfg.get("max_days", 7)),
            max_weeks=int(cfg.get("max_weeks", 6)),
        )

        # Deseasonalized recent anomaly window: z[-anom_len:] - z[-anom_len - shift : -shift]
        week = 7 * period
        if self.length >= week + min(period, 288):
            self.anom_shift = week
            self.anom_len = min(period, 288)
        elif self.length >= 2 * period:
            self.anom_shift = period
            self.anom_len = min(period, 288)
        else:
            self.anom_shift = 0
            self.anom_len = min(self.length, 192)

        self.hist_proj = nn.Linear(self.length, d_model)
        self.anom_proj = nn.Linear(self.anom_len, d_model)
        self.in_act = nn.Sequential(nn.GELU(), nn.Dropout(drop))

        # Low-rank static directed freeway/grid topology bias per head
        if channels > 1:
            self.topo_src = nn.Parameter(torch.randn(heads, channels, topo_rank) * 0.05)
            self.topo_dst = nn.Parameter(torch.randn(heads, channels, topo_rank) * 0.05)
            self.topo_scale = nn.Parameter(torch.zeros(1, heads, 1, 1))
        else:
            self.register_parameter("topo_src", None)

        self.blocks = nn.ModuleList([_GraphAttnBlock(d_model, heads, drop) for _ in range(n_layers)])
        self.out_norm = nn.LayerNorm(d_model)
        self.graph_head = nn.Sequential(nn.Dropout(fc_drop), nn.Linear(d_model, self.horizon))
        nn.init.zeros_(self.graph_head[-1].weight)
        nn.init.zeros_(self.graph_head[-1].bias)

        # Low-rank global + deseasonalized live anomaly AR skip
        self.lr_down = nn.Linear(self.length, rank, bias=False)
        self.lr_up = nn.Linear(rank, self.horizon, bias=False)
        nn.init.normal_(self.lr_down.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.lr_up.weight)

        self.anom_ar = nn.Linear(self.anom_len, self.horizon, bias=False)
        nn.init.zeros_(self.anom_ar.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        raw = x.transpose(1, 2).contiguous().float()  # [B, C, L]
        z, mu, std = self.norm.norm(raw)

        anchor = self.lag_bank(z)

        recent = z[..., -self.anom_len:]
        if self.anom_shift > 0:
            base = z[..., -self.anom_len - self.anom_shift : -self.anom_shift]
            anom = recent - base
        else:
            anom = recent - z.mean(dim=-1, keepdim=True)

        h = self.in_act(self.hist_proj(z) + self.anom_proj(anom))
        if self.channels > 1:
            tb = (torch.einsum("hcr,hkr->hck", self.topo_src, self.topo_dst).unsqueeze(0)
                  * self.topo_scale.tanh())
            for blk in self.blocks:
                h = blk(h, tb)
        res_graph = self.graph_head(self.out_norm(h))
        res_lr = self.lr_up(self.lr_down(z))
        res_anom = self.anom_ar(anom)

        out_z = anchor + res_graph + res_lr + res_anom
        return self.norm.denorm(out_z, mu, std).transpose(1, 2).contiguous()


class MultiWeekLagStarV2Net(nn.Module):
    """Upgraded O(C * M * d) PeriodicLagMultiStarNet with selectable norm ('none'/'center'/'revin'),
    deeper 3-layer M=8 cluster star pooling, and deseasonalized live anomaly injection."""

    def __init__(self, length: int, horizon: int, channels: int, cfg: dict):
        super().__init__()
        self.length = int(length)
        self.horizon = int(horizon)
        self.channels = int(channels)
        period = max(1, int(cfg.get("period", 24)))
        norm_mode = str(cfg.get("norm_mode", "none"))
        d_model = int(cfg.get("d_model", 128))
        n_cores = int(cfg.get("n_cores", 8 if channels >= 64 else 4))
        n_layers = int(cfg.get("n_layers", 3))
        drop = float(cfg.get("dropout", 0.20))
        fc_drop = float(cfg.get("fc_dropout", 0.10))
        rank = int(cfg.get("rank", 64))

        self.norm = _Norm(channels, mode=norm_mode, affine=bool(cfg.get("affine", True)))
        self.lag_bank = _CausalLagBank(
            self.length, self.horizon, channels, period,
            max_days=int(cfg.get("max_days", 7)),
            max_weeks=int(cfg.get("max_weeks", 6)),
        )
        week = 7 * period
        if self.length >= week + min(period, 288):
            self.anom_shift = week
            self.anom_len = min(period, 288)
        elif self.length >= 2 * period:
            self.anom_shift = period
            self.anom_len = min(period, 288)
        else:
            self.anom_shift = 0
            self.anom_len = min(self.length, 192)

        self.hist_proj = nn.Linear(self.length, d_model)
        self.anom_proj = nn.Linear(self.anom_len, d_model)
        self.in_act = nn.Sequential(nn.GELU(), nn.Dropout(drop))
        self.core_scores = nn.ModuleList([nn.Linear(d_model, n_cores) for _ in range(n_layers)])
        self.core_query = nn.ModuleList([nn.Linear(d_model, n_cores) for _ in range(n_layers)])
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
        self.star_head = nn.Sequential(nn.Dropout(fc_drop), nn.Linear(d_model, self.horizon))
        nn.init.zeros_(self.star_head[-1].weight)
        nn.init.zeros_(self.star_head[-1].bias)

        self.lr_down = nn.Linear(self.length, rank, bias=False)
        self.lr_up = nn.Linear(rank, self.horizon, bias=False)
        nn.init.normal_(self.lr_down.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.lr_up.weight)
        self.anom_ar = nn.Linear(self.anom_len, self.horizon, bias=False)
        nn.init.zeros_(self.anom_ar.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        raw = x.transpose(1, 2).contiguous().float()
        z, mu, std = self.norm.norm(raw)
        B, C, _ = z.shape
        anchor = self.lag_bank(z)
        recent = z[..., -self.anom_len:]
        if self.anom_shift > 0:
            anom = recent - z[..., -self.anom_len - self.anom_shift : -self.anom_shift]
        else:
            anom = recent - z.mean(dim=-1, keepdim=True)
        h = self.in_act(self.hist_proj(z) + self.anom_proj(anom))
        for sp, qp, fu, nm in zip(self.core_scores, self.core_query, self.fusers, self.norms):
            if C > 1:
                a = sp(h).softmax(dim=1)
                cores = torch.einsum("bcm,bcd->bmd", a, h)
                q = qp(h).softmax(dim=-1)
                ctx = torch.einsum("bcm,bmd->bcd", q, cores)
            else:
                ctx = h
            h = nm(h + fu(torch.cat((h, ctx), dim=-1)))
        out_z = anchor + self.star_head(h) + self.lr_up(self.lr_down(z)) + self.anom_ar(anom)
        return self.norm.denorm(out_z, mu, std).transpose(1, 2).contiguous()


class HurdleMaskedPeriodicLagNet(nn.Module):
    """Two-part Hurdle + Outage-Masked Multi-Week Periodic Lag Network (100% pure FP32 deterministic).

    General probabilistic decomposition by Law of Total Expectation for zero-inflated /
    sensor-dropout time series (e.g. highway speed dropouts, intermittent energy/sensors):
        E[Y | X] = P(live | X) * E[Y | live, X] + (1 - P(live | X)) * z_floor

    1. Strictly inside `train[:train_end]` (`bind_train_stats`), detects exact floor-value
       spikes `z_floor[c] = min(z_train[:, c])` occurring with frequency >= `min_zero_frac`
       (default 0.01). Channels without floor spikes stay live=1.0 everywhere (no-op).
    2. Masks dead readings (`x <= z_floor + 1e-4`) out of BOTH the daily/weekly periodic lag
       bank (`num / den`, falling back to channel live mean when all lags are dead!) AND
       RevIN/center window statistics (`mu_live, std_live`), so a dead `0.0` sensor 7 days ago
       NEVER corrupts a live forecast!
    3. Predicts `y_live` via smoothed masked lag anchor + O(C*M*d) Multi-Core Star residual
       over imputed `x_imp` + live recent anomaly.
    4. Predicts `p_live[b, h, c] in (0, 1)` from multi-scale causal recent live fractions
       (last 1, 12, 48, 144, 288 steps + train base rate) combined with learned horizon decay.
    """

    def __init__(self, seq_len: int, horizon: int, channels: int, cfg: dict):
        super().__init__()
        self.L = int(seq_len)
        self.H = int(horizon)
        self.C = int(channels)
        self.P = int(cfg.get("period", 288))
        self.WP = 7 * self.P
        self.norm_mode = str(cfg.get("norm_mode", "revin"))  # "revin" | "center" | "none"
        self.min_zero_frac = float(cfg.get("min_zero_frac", 0.01))
        d = int(cfg.get("d_model", 128))
        M = int(cfg.get("n_cores", 8))
        n_layers = int(cfg.get("n_layers", 2))
        drop = float(cfg.get("dropout", 0.20))
        rank = int(cfg.get("rank", 64))

        self.n_days = max(1, min(7, self.L // self.P))
        self.n_weeks = self.L // self.WP
        self.day_logits = nn.Parameter(torch.linspace(0.6, -0.4, self.n_days))
        self.week_logits = nn.Parameter(torch.zeros(max(1, self.n_weeks)))
        self.mix_dw = nn.Parameter(torch.tensor(0.3 if self.n_weeks > 0 else -6.0))
        self.smooth_k = nn.Parameter(torch.tensor([-2.3, -0.9, 0.0, -0.9, -2.3]))
        self.anc_scale = nn.Parameter(torch.ones(1, self.C, 1))
        self.anc_bias = nn.Parameter(torch.zeros(1, self.C, 1))

        # Buffers bound strictly from train[:train_end]
        self.register_buffer("z_floor", torch.full((1, self.C, 1), -1e9))
        self.register_buffer("has_floor", torch.zeros(1, self.C, 1))
        self.register_buffer("live_mean_tr", torch.zeros(1, self.C, 1))
        self.register_buffer("base_live_logit", torch.full((1, self.C, 1), 6.0))

        # Live-trajectory O(C*M*d) Multi-Core Star residual + low-rank linear + recent anomaly AR
        A = min(self.P, self.L)
        self.A = A
        self.enc = nn.Linear(self.L + A, d)
        self.drop = nn.Dropout(drop)
        self.sp = nn.ModuleList([nn.Linear(d, M) for _ in range(n_layers)])
        self.qp = nn.ModuleList([nn.Linear(d, M) for _ in range(n_layers)])
        self.fu = nn.ModuleList([
            nn.Sequential(nn.Linear(2 * d, d), nn.GELU(), nn.Dropout(drop), nn.Linear(d, d))
            for _ in range(n_layers)
        ])
        self.nm = nn.ModuleList([nn.LayerNorm(d) for _ in range(n_layers)])
        self.star_head = nn.Linear(d, self.H)
        nn.init.zeros_(self.star_head.weight)
        nn.init.zeros_(self.star_head.bias)
        self.lr_down = nn.Linear(self.L, rank, bias=False)
        self.lr_up = nn.Linear(rank, self.H, bias=False)
        nn.init.zeros_(self.lr_up.weight)
        self.anom_ar = nn.Linear(A, self.H, bias=False)
        nn.init.zeros_(self.anom_ar.weight)

        # Two-part Hurdle causal survival head: P(live[t+h] | recent live stats, h)
        # Features per channel: [live[-1], live[-6:].mean, live[-24:].mean, live[-96:].mean, live[-288:].mean, dead_now]
        self.hurdle_f = 6
        self.hurdle_mlp = nn.Sequential(
            nn.Linear(self.hurdle_f, 24),
            nn.GELU(),
            nn.Linear(24, self.H),
        )
        nn.init.zeros_(self.hurdle_mlp[-1].weight)
        nn.init.zeros_(self.hurdle_mlp[-1].bias)
        # Direct interpretable horizon-decay term for currently-dead sensor: -w_dead * exp(-h / tau)
        self.dead_init_w = nn.Parameter(torch.tensor(2.0))
        self.dead_log_tau = nn.Parameter(torch.tensor(math.log(max(96.0, self.H * 0.25))))
        self.register_buffer("h_steps", torch.arange(1, self.H + 1, dtype=torch.float32).view(1, 1, self.H))
        self.hurdle_gate = nn.Parameter(torch.tensor(0.0))  # sigmoid(0)=0.5 blend toward hurdle when active
        self.periodic_hurdle = bool(cfg.get("periodic_hurdle", False))
        if self.periodic_hurdle:
            self.per_live_w = nn.Parameter(torch.tensor(1.5))
            self.per_live_b = nn.Parameter(torch.tensor(0.0))
        self.aux_loss = None

    def bind_train_stats(self, z_train: torch.Tensor) -> None:
        # z_train: [T, C] on device, strictly train[:train_end]
        z = z_train.detach().float()
        z_min = z.min(dim=0).values  # [C]
        is_min = (z <= z_min.unsqueeze(0) + 1e-4)
        frac = is_min.float().mean(dim=0)  # [C]
        active = (frac >= self.min_zero_frac)
        live = (~is_min) | (~active.unsqueeze(0))
        live_f = live.float()
        lmean = (z * live_f).sum(dim=0) / live_f.sum(dim=0).clamp_min(1.0)
        p_live = (1.0 - frac).clamp(0.05, 0.999)
        logit = torch.log(p_live / (1.0 - p_live))
        self.z_floor = torch.where(active, z_min, torch.full_like(z_min, -1e9)).view(1, self.C, 1)
        self.has_floor = active.float().view(1, self.C, 1)
        self.live_mean_tr = lmean.view(1, self.C, 1)
        self.base_live_logit = logit.view(1, self.C, 1)

    def _smooth_circ(self, cyc: torch.Tensor) -> torch.Tensor:
        # cyc: [B, C, P]
        kw = self.smooth_k.softmax(0)
        return (
            kw[0] * torch.roll(cyc, 2, dims=-1)
            + kw[1] * torch.roll(cyc, 1, dims=-1)
            + kw[2] * cyc
            + kw[3] * torch.roll(cyc, -1, dims=-1)
            + kw[4] * torch.roll(cyc, -2, dims=-1)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, L, C] -> [B, C, L]
        xc = x.transpose(1, 2).contiguous()
        B, C, L = xc.shape
        P, H = self.P, self.H
        live = torch.where(
            self.has_floor > 0.5,
            (xc > self.z_floor + 1e-4).float(),
            torch.ones_like(xc),
        )  # [B, C, L]

        # Masked live window fallback mean
        l_cnt = live.sum(dim=-1, keepdim=True)
        w_lmean = torch.where(
            l_cnt > 0.5,
            (xc * live).sum(dim=-1, keepdim=True) / l_cnt.clamp_min(1.0),
            self.live_mean_tr.expand(B, C, 1),
        )

        # Masked daily lag bank [B, C, P]
        dw = self.day_logits.softmax(0)
        d_num = xc.new_zeros((B, C, P))
        d_den = xc.new_zeros((B, C, P))
        for d_i in range(1, self.n_days + 1):
            st = L - d_i * P
            sl_x = xc[:, :, st:st + P]
            sl_m = live[:, :, st:st + P]
            d_num = d_num + dw[d_i - 1] * (sl_x * sl_m)
            d_den = d_den + dw[d_i - 1] * sl_m
        day_cyc = torch.where(d_den > 1e-4, d_num / d_den.clamp_min(1e-4), w_lmean.expand(B, C, P))
        day_cyc_s = self._smooth_circ(day_cyc)
        reps_d = (H + P - 1) // P
        day_anc = day_cyc_s.repeat(1, 1, reps_d)[:, :, :H]

        # Masked weekly lag bank [B, C, H] if L >= 7*P
        if self.n_weeks > 0:
            ww = self.week_logits[:self.n_weeks].softmax(0)
            w_num = xc.new_zeros((B, C, self.WP))
            w_den = xc.new_zeros((B, C, self.WP))
            for w_i in range(1, self.n_weeks + 1):
                st = L - w_i * self.WP
                sl_x = xc[:, :, st:st + self.WP]
                sl_m = live[:, :, st:st + self.WP]
                w_num = w_num + ww[w_i - 1] * (sl_x * sl_m)
                w_den = w_den + ww[w_i - 1] * sl_m
            day_tile_w = day_cyc_s.repeat(1, 1, 7)
            wk_cyc = torch.where(w_den > 1e-4, w_num / w_den.clamp_min(1e-4), day_tile_w)
            wk_cyc_s = self._smooth_circ(wk_cyc)
            reps_w = (H + self.WP - 1) // self.WP
            wk_anc = wk_cyc_s.repeat(1, 1, reps_w)[:, :, :H]
            g_w = torch.sigmoid(self.mix_dw)
            anc_raw = g_w * wk_anc + (1.0 - g_w) * day_anc
        else:
            anc_raw = day_anc

        # Impute dead historical samples cleanly using repeating daily live cycle (no 0.0 corruption!)
        reps_l = (L + P - 1) // P
        hist_fill = day_cyc_s.repeat(1, 1, reps_l)[:, :, -L:]
        x_imp = live * xc + (1.0 - live) * hist_fill

        # Masked-window normalization
        if self.norm_mode == "none":
            mu = xc.new_zeros((B, C, 1))
            std = xc.new_ones((B, C, 1))
        elif self.norm_mode == "center":
            mu = w_lmean
            std = xc.new_ones((B, C, 1))
        else:
            mu = w_lmean
            l_var = ((x_imp - mu).square() * live).sum(dim=-1, keepdim=True) / l_cnt.clamp_min(1.0)
            std = torch.where(l_cnt > 4.0, (l_var + 1e-4).sqrt(), xc.new_ones((B, C, 1)))

        z = (x_imp - mu) / std
        anc_z = (anc_raw - mu) / std
        anchor = self.anc_scale * anc_z + self.anc_bias

        # Recent live deseasonalized anomaly (last A steps minus daily live cycle)
        A = self.A
        anom = (x_imp[:, :, -A:] - hist_fill[:, :, -A:]) / std

        h = self.drop(F.gelu(self.enc(torch.cat((z, anom), dim=-1))))
        for sp, qp, fu, nm in zip(self.sp, self.qp, self.fu, self.nm):
            if C > 1:
                a = sp(h).softmax(dim=1)
                cores = torch.einsum("bcm,bcd->bmd", a, h)
                q = qp(h).softmax(dim=-1)
                ctx = torch.einsum("bcm,bmd->bcd", q, cores)
            else:
                ctx = h
            h = nm(h + fu(torch.cat((h, ctx), dim=-1)))

        y_live_z = anchor + self.star_head(h) + self.lr_up(self.lr_down(z)) + self.anom_ar(anom)
        y_live = mu + y_live_z * std  # [B, C, H]

        # Causal two-part hurdle expectation: E[Y] = p_live * y_live + (1 - p_live) * z_floor
        l1 = live[:, :, -1:]
        l6 = live[:, :, -min(6, L):].mean(dim=-1, keepdim=True)
        l24 = live[:, :, -min(24, L):].mean(dim=-1, keepdim=True)
        l96 = live[:, :, -min(96, L):].mean(dim=-1, keepdim=True)
        l288 = live[:, :, -min(288, L):].mean(dim=-1, keepdim=True)
        dead_now = 1.0 - l1
        h_feat = torch.cat((l1, l6, l24, l96, l288, dead_now), dim=-1)  # [B, C, 6]
        tau = F.softplus(self.dead_log_tau).clamp_min(6.0)
        decay = torch.exp(-self.h_steps / tau)  # [1, 1, H]
        logit_live = self.base_live_logit - F.softplus(self.dead_init_w) * dead_now * decay + self.hurdle_mlp(h_feat)
        if self.periodic_hurdle:
            # Same-time-of-day empirical live probability from weighted daily lag mask d_den in [0, 1]
            p_per = d_den.clamp(1e-3, 1.0 - 1e-3)
            per_logit = torch.log(p_per / (1.0 - p_per)).repeat(1, 1, reps_d)[:, :, :H]
            logit_live = logit_live + F.softplus(self.per_live_w) * per_logit + self.per_live_b
        p_live = torch.sigmoid(logit_live)
        y_hurdle = p_live * y_live + (1.0 - p_live) * self.z_floor
        y_out = torch.where(self.has_floor > 0.5, y_hurdle, y_live)
        return y_out.transpose(1, 2).contiguous()


PERIODIC_LAG_FAMILIES = {
    "PeriodicLagMultiStarNet": PeriodicLagMultiStarNet,
    "PeriodicLagGraphFormerNet": PeriodicLagGraphFormerNet,
    "MultiWeekLagStarV2Net": MultiWeekLagStarV2Net,
    "HurdleMaskedPeriodicLagNet": HurdleMaskedPeriodicLagNet,
}
