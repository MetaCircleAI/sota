"""Sparse multi-week/annual echo, robust median RevIN, spectral echo DUET, N-HiTS, and ModernTCN models."""
from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F


class _Norm(nn.Module):
    def __init__(self, channels: int, mode: str = "revin", affine: bool = True, eps: float = 1e-5,
                 rec_win: int = 48, min_scale: float = 0.25, clip_tau: float = 6.0, init_rec_logit: float = 1.5):
        super().__init__()
        self.mode = mode
        self.eps = eps
        self.rec_win = int(rec_win)
        self.min_scale = float(min_scale)
        self.clip_tau = float(clip_tau)
        self.affine = affine and mode != "none"
        if mode == "median":
            self.rec_mix_logit = nn.Parameter(torch.tensor(float(init_rec_logit)))
        else:
            self.register_parameter("rec_mix_logit", None)
        if self.affine:
            self.weight = nn.Parameter(torch.ones(1, channels, 1))
            self.bias = nn.Parameter(torch.zeros(1, channels, 1))
        else:
            self.register_parameter("weight", None)
            self.register_parameter("bias", None)

    def stats(self, raw: torch.Tensor) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        if self.mode == "none":
            return None, None
        if self.mode == "center":
            return raw.detach().mean(dim=-1, keepdim=True), None
        if self.mode == "median":
            med_full, med_rec, scale, _ = _robust_stats(raw.detach().float(), self.rec_win, self.min_scale)
            g = torch.sigmoid(self.rec_mix_logit)
            mu = g * med_rec + (1.0 - g) * med_full
            return mu.to(raw.dtype), scale.to(raw.dtype)
        var, mu = torch.var_mean(raw.detach(), dim=-1, unbiased=False, keepdim=True)
        return mu, (var + self.eps).sqrt()

    def apply_norm(self, raw: torch.Tensor, mu: torch.Tensor | None, std: torch.Tensor | None) -> torch.Tensor:
        if self.mode == "none":
            return raw
        z = (raw - mu) if std is None else (raw - mu) / std
        if self.mode == "median":
            z = self.clip_tau * torch.tanh(z / self.clip_tau)
        if self.affine:
            z = z * self.weight + self.bias
        return z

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
        B, C, D = x.shape
        h = self.n1(x)
        qkv = self.qkv(h).view(B, C, 3, self.heads, self.hd).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        scale = 1.0 / math.sqrt(self.hd)
        scores = torch.matmul(q, k.transpose(-2, -1)) * scale
        if topo_bias is not None:
            scores = scores + topo_bias
        attn = self.drop(scores.softmax(dim=-1))
        out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(B, C, D)
        x = x + self.drop(self.proj(out))
        x = x + self.ff(self.n2(x))
        return x


def _build_sparse_lags(cfg: dict, period: int, week: int, l_dense: int) -> tuple[list[int], list[float], int]:
    """Return sorted unique positive lag offsets (steps before origin), init logits, and base_win."""
    raw_lags = cfg.get("lags")
    if raw_lags is not None:
        lags = sorted({int(l) for l in raw_lags if int(l) > 0})
    else:
        lag_set: set[int] = set()
        if period < week:
            for d in range(1, int(cfg.get("max_days", 3)) + 1):
                if d * period <= l_dense:
                    lag_set.add(d * period)
        for w in cfg.get("weeks", (1, 2, 3, 4, 6, 8)):
            lag_set.add(int(w) * week)
        for aw in cfg.get("annual_weeks", ()):
            lag_set.add(int(aw) * week)
        lags = sorted(lag_set)
    if not lags:
        lags = [period]

    logits = []
    for l in lags:
        if l == week:
            logits.append(1.10)
        elif l == 2 * week:
            logits.append(0.85)
        elif l in (3 * week, 4 * week):
            logits.append(0.60)
        elif l % week == 0 and 48 * week <= l <= 55 * week:
            logits.append(0.75 if l == 52 * week else 0.35)
        elif l == period:
            logits.append(0.45)
        elif l % week == 0:
            logits.append(0.25)
        else:
            logits.append(-0.10)

    base_win = int(cfg.get("base_win", min(week, l_dense)))
    base_win = max(1, min(base_win, l_dense))
    return lags, logits, base_win


def _gather_1d(series: torch.Tensor, origins: torch.Tensor, rel: torch.Tensor) -> torch.Tensor:
    """Gather strictly causal slices: returns [B, C, len(rel)] for offsets rel < 0."""
    # series: [T, C], origins: [B], rel: [M] (all negative ints, strictly < 0)
    idx = (origins[:, None] + rel[None, :]).clamp_min(0)  # [B, M]
    return series[idx].transpose(1, 2).contiguous().float()


class _SparseMultiScaleBase(nn.Module):
    """Shared strictly-causal sparse lag gathering, YoY matched-baseline alignment, and anchor."""

    def __init__(self, length: int, horizon: int, channels: int, cfg: dict):
        super().__init__()
        self.length = int(length)  # max lookback contract (seq_len)
        self.horizon = int(horizon)
        self.channels = int(channels)
        self.period = max(1, int(cfg.get("period", 24)))
        self.week = int(cfg.get("week_len", 7 * self.period if self.period >= 24 else self.period))
        self.l_dense = int(cfg.get("l_dense", min(self.length, 672)))
        self.norm_mode = str(cfg.get("norm_mode", "revin"))
        self.echo_align = str(cfg.get("echo_align", "delta" if self.norm_mode != "none" else "none"))
        # "none" | "delta" (shift-invariant YoY baseline) | "revin" (shift+scale invariant)
        self.delta_thresh = int(cfg.get("delta_thresh", 2 * self.week))
        self.causal_mask = bool(cfg.get("causal_mask", True))

        self.lags, init_logits, self.base_win = _build_sparse_lags(cfg, self.period, self.week, self.l_dense)
        self.n_lags = len(self.lags)
        self.max_req = max(
            [self.l_dense] + [
                l + (self.base_win if (self.echo_align != "none" and l >= self.delta_thresh) else 2)
                for l in self.lags
            ]
        )
        # Ensure min_origin exposes early training rows when causal_mask=True
        self.min_origin = self.l_dense if self.causal_mask else self.max_req

        # Identify primary annual lag for YoY anomaly feature (if present)
        ann_cands = [i for i, l in enumerate(self.lags) if 48 * self.week <= l <= 55 * self.week]
        if ann_cands:
            self.yoy_lag_idx = min(ann_cands, key=lambda i: abs(self.lags[i] - 52 * self.week))
            self.yoy_lag = self.lags[self.yoy_lag_idx]
        else:
            self.yoy_lag_idx = -1
            self.yoy_lag = 0

        # Precompute strictly negative relative index tensors for each lag echo (+ 5-tap pad)
        t = torch.arange(self.horizon, dtype=torch.long)
        self.register_buffer("rel_dense", torch.arange(-self.l_dense, 0, dtype=torch.long))
        self.register_buffer("rel_base_now", torch.arange(-self.base_win, 0, dtype=torch.long))

        req_per_lag: list[int] = []
        use_align: list[bool] = []
        echo_rels: list[torch.Tensor] = []
        base_rels: list[torch.Tensor] = []
        align_indices: list[int] = []
        for k, l in enumerate(self.lags):
            # Strict causal target-aligned indices in [-l, -1]
            if l >= self.horizon:
                # Pad 2 steps left & right, strictly clamping upper bound to -1 (< origin!)
                raw_rel = torch.arange(-l - 2, -l + self.horizon + 2, dtype=torch.long)
                pad_left = int((-raw_rel.min()).item())
                raw_rel = raw_rel.clamp_max(-1)
            else:
                # Tile the most recent `l` steps modulo `l` strictly in [-l, -1]
                base_idx = -l + (t % l)
                raw_rel = torch.cat((base_idx[:1], base_idx[:1], base_idx, base_idx[-1:], base_idx[-1:]))
                pad_left = l
            self.register_buffer(f"rel_echo_{k}", raw_rel)
            echo_rels.append(raw_rel)

            align_k = (self.echo_align != "none") and (l >= self.delta_thresh)
            use_align.append(align_k)
            if align_k:
                brel = torch.arange(-l - self.base_win, -l, dtype=torch.long)
                self.register_buffer(f"rel_base_{k}", brel)
                base_rels.append(brel)
                align_indices.append(k)
                req_per_lag.append(max(pad_left, l + self.base_win))
            else:
                req_per_lag.append(pad_left)
        self.use_align = use_align
        self.req_per_lag = req_per_lag
        self.align_indices = align_indices
        self.register_buffer("req_tensor", torch.tensor(req_per_lag, dtype=torch.long))
        self.register_buffer("rel_echo_all", torch.cat(echo_rels, dim=0))  # [K * (H + 4)]
        if base_rels:
            self.register_buffer("rel_base_all", torch.cat(base_rels, dim=0))  # [Ka * base_win]
        else:
            self.register_buffer("rel_base_all", torch.empty(0, dtype=torch.long))

        # Recent live deseasonalized anomaly config
        if self.l_dense >= self.week + min(self.period, 288):
            self.anom_shift = self.week
            self.anom_len = min(self.period, 288)
        elif self.l_dense >= 2 * self.period:
            self.anom_shift = self.period
            self.anom_len = min(self.period, 288)
        else:
            self.anom_shift = 0
            self.anom_len = min(self.l_dense, 192)

        if self.yoy_lag > 0:
            self.yoy_len = min(self.anom_len, self.base_win)
            self.register_buffer("rel_yoy_prev", torch.arange(-self.yoy_lag - self.yoy_len, -self.yoy_lag, dtype=torch.long))
        else:
            self.yoy_len = 0

        self.norm = _Norm(
            channels, mode=self.norm_mode, affine=bool(cfg.get("affine", True)),
            rec_win=int(cfg.get("rec_win", 48)),
            min_scale=float(cfg.get("min_scale", 0.25)),
            clip_tau=float(cfg.get("clip_tau", 6.0)),
            init_rec_logit=float(cfg.get("init_rec_logit", 1.5)),
        )

        # Learnable 5-tap phase-jitter smoother + horizon-modulated per-channel lag softmax
        self.smooth_k = nn.Parameter(torch.tensor([-2.3, -0.9, 0.0, -0.9, -2.3], dtype=torch.float32))
        self.smooth_mix = nn.Parameter(torch.tensor(0.0))
        self.lag_global = nn.Parameter(torch.tensor(init_logits, dtype=torch.float32).view(1, 1, self.n_lags, 1))
        self.lag_chan = nn.Parameter(torch.zeros(1, channels, self.n_lags, 1))
        h_r = min(16, max(4, self.horizon // 16))
        grid = torch.linspace(-1.0, 1.0, self.horizon, dtype=torch.float32)
        freqs = torch.arange(1, h_r + 1, dtype=torch.float32)[:, None]
        self.register_buffer("h_basis", torch.cos(freqs * grid[None, :] * math.pi))
        self.lag_h_coef = nn.Parameter(torch.zeros(self.n_lags, h_r))
        self.anchor_damp = nn.Parameter(torch.full((1, channels, 1), 2.0))

    def _smooth_padded(self, ep: torch.Tensor) -> torch.Tensor:
        # ep: [B, C, H + 4] -> [B, C, H]
        kw = self.smooth_k.softmax(dim=0)
        center = ep[..., 2:-2]
        sm = (
            kw[0] * ep[..., :-4]
            + kw[1] * ep[..., 1:-3]
            + kw[2] * center
            + kw[3] * ep[..., 3:-1]
            + kw[4] * ep[..., 4:]
        )
        alpha = self.smooth_mix.sigmoid()
        return (1.0 - alpha) * center + alpha * sm

    def _extract_features_from_series(self, series: torch.Tensor, origins: torch.Tensor):
        raw_rec = _gather_1d(series, origins, self.rel_dense)  # [B, C, L_dense]
        mu, std = self.norm.stats(raw_rec)
        z_rec = self.norm.apply_norm(raw_rec, mu, std)

        # Single fused CUDA gather for all K lag echoes: [B, C, K, H+4]
        B, C, _ = raw_rec.shape
        K, Hp4 = self.n_lags, self.horizon + 4
        ep_all = _gather_1d(series, origins, self.rel_echo_all).view(B, C, K, Hp4)

        if self.align_indices:
            Ka = len(self.align_indices)
            bk_all = _gather_1d(series, origins, self.rel_base_all).view(B, C, Ka, self.base_win)
            b_now = raw_rec[..., -self.base_win:].unsqueeze(2)  # [B, C, 1, bw]
            if self.echo_align == "revin":
                vb_now, mb_now = torch.var_mean(b_now.detach(), dim=-1, unbiased=False, keepdim=True)
                sb_now = (vb_now + 1e-4).sqrt()
                vbk, mbk = torch.var_mean(bk_all.detach(), dim=-1, unbiased=False, keepdim=True)
                sbk = (vbk + 1e-4).sqrt()
                ratio = (sb_now / sbk).clamp(0.25, 4.0)
                ep_sub = (ep_all[:, :, self.align_indices, :] - mbk) * ratio + mb_now
            else:
                if self.norm_mode == "median":
                    mb_now = _robust_median(b_now.detach().float()).to(b_now.dtype)
                    mbk = _robust_median(bk_all.detach().float()).to(bk_all.dtype)
                else:
                    mb_now = b_now.detach().mean(dim=-1, keepdim=True)
                    mbk = bk_all.detach().mean(dim=-1, keepdim=True)
                ep_sub = (ep_all[:, :, self.align_indices, :] - mbk) + mb_now
            if Ka == K:
                ep_all = ep_sub
            else:
                ep_list = list(ep_all.unbind(dim=2))
                for j, k_idx in enumerate(self.align_indices):
                    ep_list[k_idx] = ep_sub[:, :, j, :]
                ep_all = torch.stack(ep_list, dim=2)

        if self.norm_mode != "none":
            mu4 = mu.unsqueeze(2)
            ez_all = (ep_all - mu4) if std is None else (ep_all - mu4) / std.unsqueeze(2)
            if self.norm_mode == "median":
                ez_all = self.norm.clip_tau * torch.tanh(ez_all / self.norm.clip_tau)
            if self.norm.affine:
                ez_all = ez_all * self.norm.weight.unsqueeze(2) + self.norm.bias.unsqueeze(2)
        else:
            ez_all = ep_all

        avail_mat = (origins[:, None] >= self.req_tensor[None, :]).to(dtype=z_rec.dtype).view(B, 1, K, 1)
        ez_all = self._smooth_padded(ez_all) * avail_mat  # [B, C, K, H]

        # Guarantee at least one lag is active (fallback to shortest lag if origin is tiny)
        any_avail = avail_mat.sum(dim=2, keepdim=True) > 0.5
        fallback = torch.zeros_like(avail_mat)
        fallback[:, :, 0:1, :] = 1.0
        avail_safe = torch.where(any_avail, avail_mat, fallback)

        h_mod = (self.lag_h_coef @ self.h_basis).view(1, 1, K, self.horizon)
        logits = (self.lag_global + self.lag_chan + h_mod).masked_fill(avail_safe < 0.5, -1e9)
        w_lag = logits.softmax(dim=2)  # [B, C, K, H]
        anchor = self.anchor_damp.sigmoid() * (w_lag * ez_all).sum(dim=2)

        recent = z_rec[..., -self.anom_len:]
        if self.anom_shift > 0:
            anom = recent - z_rec[..., -self.anom_len - self.anom_shift : -self.anom_shift]
        else:
            anom = recent - z_rec.mean(dim=-1, keepdim=True)

        yoy_anom = None
        if self.yoy_lag > 0:
            yoy_req = self.yoy_lag + self.yoy_len
            yoy_av = (origins >= yoy_req).to(dtype=z_rec.dtype).view(-1, 1, 1)
            prev_raw = _gather_1d(series, origins, self.rel_yoy_prev)
            cur_raw = raw_rec[..., -self.yoy_len:]
            if self.echo_align != "none":
                diff_raw = (cur_raw - cur_raw.detach().mean(dim=-1, keepdim=True)) - (
                    prev_raw - prev_raw.detach().mean(dim=-1, keepdim=True)
                )
            else:
                diff_raw = cur_raw - prev_raw
            if std is not None:
                yoy_anom = (diff_raw / std) * yoy_av
            else:
                yoy_anom = diff_raw * yoy_av

        return z_rec, anchor, anom, yoy_anom, mu, std

    def _extract_features_from_window(self, x: torch.Tensor):
        # Standard [B, L, C] interface -> exact mathematical match to forward_from_series when L >= max_req
        B, L, C = x.shape
        raw = x.transpose(1, 2).contiguous().float()  # [B, C, L]
        raw_rec = raw[..., -self.l_dense:]
        mu, std = self.norm.stats(raw_rec)
        z_rec = self.norm.apply_norm(raw_rec, mu, std)

        b_now = raw_rec[..., -self.base_win:]
        if self.echo_align == "revin":
            vb_now, mb_now = torch.var_mean(b_now.detach(), dim=-1, unbiased=False, keepdim=True)
            sb_now = (vb_now + 1e-4).sqrt()
        else:
            mb_now = _robust_median(b_now.detach().float()).to(b_now.dtype) if self.norm_mode == "median" else b_now.detach().mean(dim=-1, keepdim=True)
            sb_now = None

        echo_zs = []
        avails = []
        for k in range(self.n_lags):
            req = self.req_per_lag[k]
            ok = float(L >= req)
            avail_k = raw.new_full((B, 1, 1), ok)
            rel_e = (L + getattr(self, f"rel_echo_{k}")).clamp(0, L - 1)
            ep_raw = raw.index_select(-1, rel_e)
            if self.use_align[k]:
                rel_b = (L + getattr(self, f"rel_base_{k}")).clamp(0, L - 1)
                bk = raw.index_select(-1, rel_b)
                if self.echo_align == "revin":
                    vbk, mbk = torch.var_mean(bk.detach(), dim=-1, unbiased=False, keepdim=True)
                    sbk = (vbk + 1e-4).sqrt()
                    ratio = (sb_now / sbk).clamp(0.25, 4.0)
                    ep_aligned = (ep_raw - mbk) * ratio + mb_now
                else:
                    mbk = _robust_median(bk.detach().float()).to(bk.dtype) if self.norm_mode == "median" else bk.detach().mean(dim=-1, keepdim=True)
                    ep_aligned = (ep_raw - mbk) + mb_now
                ez = self.norm.apply_norm(ep_aligned, mu, std)
            else:
                ez = self.norm.apply_norm(ep_raw, mu, std)
            ez = self._smooth_padded(ez) * avail_k
            echo_zs.append(ez)
            avails.append(avail_k)

        avail_mat = torch.stack(avails, dim=2)
        any_avail = avail_mat.sum(dim=2, keepdim=True) > 0.5
        fallback = torch.zeros_like(avail_mat)
        fallback[:, :, 0:1, :] = 1.0
        avail_safe = torch.where(any_avail, avail_mat, fallback)

        h_mod = (self.lag_h_coef @ self.h_basis).view(1, 1, self.n_lags, self.horizon)
        logits = (self.lag_global + self.lag_chan + h_mod).masked_fill(avail_safe < 0.5, -1e9)
        w_lag = logits.softmax(dim=2)
        acc = torch.zeros_like(echo_zs[0])
        for k in range(self.n_lags):
            acc = acc + w_lag[:, :, k, :] * echo_zs[k]
        anchor = self.anchor_damp.sigmoid() * acc

        recent = z_rec[..., -self.anom_len:]
        if self.anom_shift > 0:
            anom = recent - z_rec[..., -self.anom_len - self.anom_shift : -self.anom_shift]
        else:
            anom = recent - z_rec.mean(dim=-1, keepdim=True)

        yoy_anom = None
        if self.yoy_lag > 0:
            yoy_req = self.yoy_lag + self.yoy_len
            yoy_av = raw.new_full((B, 1, 1), float(L >= yoy_req))
            rel_yp = (L + self.rel_yoy_prev).clamp(0, L - 1)
            prev_raw = raw.index_select(-1, rel_yp)
            cur_raw = raw_rec[..., -self.yoy_len:]
            if self.echo_align != "none":
                diff_raw = (cur_raw - cur_raw.detach().mean(dim=-1, keepdim=True)) - (
                    prev_raw - prev_raw.detach().mean(dim=-1, keepdim=True)
                )
            else:
                diff_raw = cur_raw - prev_raw
            yoy_anom = (diff_raw / std if std is not None else diff_raw) * yoy_av

        return z_rec, anchor, anom, yoy_anom, mu, std


class SparseAnnualGraphFormerNet(_SparseMultiScaleBase):
    """Sparse Multi-Week + Annual-Echo Inverted Cross-Sensor Graph Transformer (C <= 400)."""

    def __init__(self, length: int, horizon: int, channels: int, cfg: dict):
        super().__init__(length, horizon, channels, cfg)
        d_model = int(cfg.get("d_model", 128 if channels <= 256 else 96))
        heads = int(cfg.get("heads", 4))
        n_layers = int(cfg.get("n_layers", 2))
        topo_rank = int(cfg.get("topo_rank", 16))
        drop = float(cfg.get("dropout", 0.20))
        fc_drop = float(cfg.get("fc_dropout", 0.10))
        rank = int(cfg.get("rank", 64))

        self.hist_proj = nn.Linear(self.l_dense, d_model)
        self.anom_proj = nn.Linear(self.anom_len, d_model)
        self.anc_proj = nn.Linear(self.horizon, d_model)
        self.yoy_proj = nn.Linear(self.yoy_len, d_model) if self.yoy_len > 0 else None
        self.in_act = nn.Sequential(nn.GELU(), nn.Dropout(drop))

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

        self.lr_down = nn.Linear(self.l_dense, rank, bias=False)
        self.lr_up = nn.Linear(rank, self.horizon, bias=False)
        nn.init.normal_(self.lr_down.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.lr_up.weight)

        self.anom_ar = nn.Linear(self.anom_len, self.horizon, bias=False)
        nn.init.zeros_(self.anom_ar.weight)

    def _head(self, z_rec, anchor, anom, yoy_anom, mu, std) -> torch.Tensor:
        h = self.hist_proj(z_rec) + self.anom_proj(anom) + self.anc_proj(anchor)
        if self.yoy_proj is not None and yoy_anom is not None:
            h = h + self.yoy_proj(yoy_anom)
        h = self.in_act(h)
        if self.channels > 1:
            tb = (torch.einsum("hcr,hkr->hck", self.topo_src, self.topo_dst).unsqueeze(0)
                  * self.topo_scale.tanh())
            for blk in self.blocks:
                h = blk(h, tb)
        out_z = anchor + self.graph_head(self.out_norm(h)) + self.lr_up(self.lr_down(z_rec)) + self.anom_ar(anom)
        return self.norm.denorm(out_z, mu, std).transpose(1, 2).contiguous()

    def forward_from_series(self, series: torch.Tensor, origins: torch.Tensor) -> torch.Tensor:
        return self._head(*self._extract_features_from_series(series, origins))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self._head(*self._extract_features_from_window(x))


class SparseAnnualStarV2Net(_SparseMultiScaleBase):
    """O(C * M * d) Sparse Multi-Week + Annual-Echo Multi-Core Cluster Star Network (any C)."""

    def __init__(self, length: int, horizon: int, channels: int, cfg: dict):
        super().__init__(length, horizon, channels, cfg)
        d_model = int(cfg.get("d_model", 128))
        n_cores = int(cfg.get("n_cores", 8 if channels >= 64 else 4))
        n_layers = int(cfg.get("n_layers", 3))
        drop = float(cfg.get("dropout", 0.20))
        fc_drop = float(cfg.get("fc_dropout", 0.10))
        rank = int(cfg.get("rank", 64))

        self.hist_proj = nn.Linear(self.l_dense, d_model)
        self.anom_proj = nn.Linear(self.anom_len, d_model)
        self.anc_proj = nn.Linear(self.horizon, d_model)
        self.yoy_proj = nn.Linear(self.yoy_len, d_model) if self.yoy_len > 0 else None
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

        self.lr_down = nn.Linear(self.l_dense, rank, bias=False)
        self.lr_up = nn.Linear(rank, self.horizon, bias=False)
        nn.init.normal_(self.lr_down.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.lr_up.weight)

        self.anom_ar = nn.Linear(self.anom_len, self.horizon, bias=False)
        nn.init.zeros_(self.anom_ar.weight)

    def _head(self, z_rec, anchor, anom, yoy_anom, mu, std) -> torch.Tensor:
        C = self.channels
        h = self.hist_proj(z_rec) + self.anom_proj(anom) + self.anc_proj(anchor)
        if self.yoy_proj is not None and yoy_anom is not None:
            h = h + self.yoy_proj(yoy_anom)
        h = self.in_act(h)
        for sp, qp, fu, nm in zip(self.core_scores, self.core_query, self.fusers, self.norms):
            if C > 1:
                a = sp(h).softmax(dim=1)
                cores = torch.einsum("bcm,bcd->bmd", a, h)
                q = qp(h).softmax(dim=-1)
                ctx = torch.einsum("bcm,bmd->bcd", q, cores)
            else:
                ctx = h
            h = nm(h + fu(torch.cat((h, ctx), dim=-1)))
        out_z = anchor + self.star_head(h) + self.lr_up(self.lr_down(z_rec)) + self.anom_ar(anom)
        return self.norm.denorm(out_z, mu, std).transpose(1, 2).contiguous()

    def forward_from_series(self, series: torch.Tensor, origins: torch.Tensor) -> torch.Tensor:
        return self._head(*self._extract_features_from_series(series, origins))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self._head(*self._extract_features_from_window(x))


def _robust_median(x: torch.Tensor) -> torch.Tensor:
    """Deterministic forward median along last dim (detached, no sort backward needed)."""
    L = x.shape[-1]
    sx = x.detach().sort(dim=-1).values
    if L % 2 == 1:
        return sx[..., L // 2 : L // 2 + 1]
    return 0.5 * (sx[..., L // 2 - 1 : L // 2] + sx[..., L // 2 : L // 2 + 1])


def _robust_stats(raw: torch.Tensor, rec_win: int = 14, min_scale: float = 0.25):
    """50%-breakdown-point Median + MAD/IQR stats along last dim [B, C, L]."""
    with torch.no_grad():
        L = raw.shape[-1]
        sx = raw.sort(dim=-1).values
        med_full = sx[..., L // 2 : L // 2 + 1] if (L % 2 == 1) else 0.5 * (sx[..., L // 2 - 1 : L // 2] + sx[..., L // 2 : L // 2 + 1])
        q25 = sx[..., max(0, L // 4) : max(0, L // 4) + 1]
        q75 = sx[..., min(L - 1, (3 * L) // 4) : min(L - 1, (3 * L) // 4) + 1]
        iqr_s = 0.7413 * (q75 - q25)
        mad_s = 1.4826 * _robust_median((raw - med_full).abs())
        scale = torch.maximum(mad_s, iqr_s).clamp_min(min_scale)
        rw = min(L, max(3, int(rec_win)))
        med_rec = _robust_median(raw[..., -rw:])
        # Also clipped/trimmed recent mean-free scale
        scale_rec = (1.4826 * _robust_median((raw[..., -rw:] - med_rec).abs())).clamp_min(min_scale)
    return med_full, med_rec, scale, scale_rec


def _weekly_median_cycle(z: torch.Tensor, period: int, horizon: int) -> torch.Tensor:
    """Robust per-phase median across trailing complete weeks [B, C, L] -> [B, C, H]."""
    B, C, L = z.shape
    p = max(1, period)
    nw = L // p
    if nw >= 3:
        tail = z[..., -nw * p :].view(B, C, nw, p).permute(0, 1, 3, 2)  # [B, C, p, nw]
        cyc = _robust_median(tail).squeeze(-1)  # [B, C, p]
    elif nw >= 1:
        cyc = z[..., -nw * p :].view(B, C, nw, p).mean(dim=2)
    else:
        cyc = z.mean(dim=-1, keepdim=True).expand(B, C, p)
    reps = (horizon + p - 1) // p
    return cyc.repeat(1, 1, reps)[..., :horizon]


class RobustMedianRevINLinearNet(nn.Module):
    """Law #9: 50%-breakdown-point Median/MAD RevIN + Soft-Tanh Winsorization + Weekly Median Anchor.

    Rejects transient extreme viral impulses (e.g. 1-5 day 1,000-36,000 sigma spikes) inside the
    lookback window while faithfully tracking sustained regime shifts and weekly seasonality.
    """

    def __init__(self, length: int, horizon: int, channels: int, cfg: dict):
        super().__init__()
        self.length = int(length)
        self.horizon = int(horizon)
        self.channels = int(channels)
        self.period = max(1, int(cfg.get("period", 7)))
        self.rec_win = int(cfg.get("rec_win", 14))
        self.min_scale = float(cfg.get("min_scale", 0.25))
        self.clip_tau = float(cfg.get("clip_tau", 6.0))
        self.allow_shrink = bool(cfg.get("allow_shrink", False))
        self.max_level = float(cfg.get("max_level", 0.0))  # 0 = strictly shift-equivariant (no level clamp)

        self.rec_mix_logit = nn.Parameter(torch.tensor(float(cfg.get("init_rec_logit", 0.5))))
        self.rec_mix_h = nn.Parameter(torch.zeros(1, 1, self.horizon))
        self.cyc_w = nn.Parameter(torch.tensor(0.35))
        self.lin = nn.Linear(self.length, self.horizon)
        nn.init.zeros_(self.lin.weight)
        nn.init.zeros_(self.lin.bias)
        self.drop = nn.Dropout(float(cfg.get("dropout", 0.15)))
        if self.allow_shrink:
            self.shrink_logit = nn.Parameter(torch.full((1, 1, self.horizon), 2.2))  # sigmoid(2.2) ~= 0.90
            self.scale_damp = nn.Parameter(torch.tensor(1.5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        raw = x.transpose(1, 2).contiguous().float()  # [B, C, L]
        med_full, med_rec, scale, _ = _robust_stats(raw, self.rec_win, self.min_scale)
        g_in = torch.sigmoid(self.rec_mix_logit)
        base_in = g_in * med_rec + (1.0 - g_in) * med_full
        z_raw = (raw - base_in) / scale
        z = self.clip_tau * torch.tanh(z_raw / self.clip_tau)

        cyc = _weekly_median_cycle(z, self.period, self.horizon)
        y_z = self.cyc_w.tanh() * cyc + self.lin(self.drop(z))
        # Clamp normalized prediction delta safely so extreme residual extrapolation cannot explode
        y_z = self.clip_tau * torch.tanh(y_z / self.clip_tau)

        g_h = torch.sigmoid(self.rec_mix_logit + self.rec_mix_h)
        level = g_h * med_rec + (1.0 - g_h) * med_full
        if self.max_level > 0.0:
            level = self.max_level * torch.tanh(level / self.max_level)
        if self.allow_shrink:
            y = torch.sigmoid(self.shrink_logit) * level + torch.sigmoid(self.scale_damp) * scale * y_z
        else:
            y = level + scale * y_z
        return y.transpose(1, 2).contiguous()


class RobustMedianRevINStarNet(nn.Module):
    """Law #9: Robust Median/MAD RevIN + Soft-Winsorized O(C * M * d) Multi-Core Star Network."""

    def __init__(self, length: int, horizon: int, channels: int, cfg: dict):
        super().__init__()
        self.length = int(length)
        self.horizon = int(horizon)
        self.channels = int(channels)
        self.period = max(1, int(cfg.get("period", 7)))
        self.rec_win = int(cfg.get("rec_win", 14))
        self.min_scale = float(cfg.get("min_scale", 0.25))
        self.clip_tau = float(cfg.get("clip_tau", 6.0))
        self.allow_shrink = bool(cfg.get("allow_shrink", False))
        d_model = int(cfg.get("d_model", 64))
        n_cores = int(cfg.get("n_cores", 8))
        n_layers = int(cfg.get("n_layers", 2))
        drop = float(cfg.get("dropout", 0.25))
        rank = int(cfg.get("rank", 32))

        self.rec_mix_logit = nn.Parameter(torch.tensor(float(cfg.get("init_rec_logit", 0.5))))
        self.rec_mix_h = nn.Parameter(torch.zeros(1, 1, self.horizon))
        self.cyc_w = nn.Parameter(torch.tensor(0.35))
        self.enc = nn.Sequential(nn.Linear(self.length, d_model), nn.GELU(), nn.Dropout(drop))
        self.core_scores = nn.ModuleList([nn.Linear(d_model, n_cores) for _ in range(n_layers)])
        self.core_query = nn.ModuleList([nn.Linear(d_model, n_cores) for _ in range(n_layers)])
        self.fusers = nn.ModuleList([
            nn.Sequential(nn.Linear(2 * d_model, d_model), nn.GELU(), nn.Dropout(drop), nn.Linear(d_model, d_model), nn.Dropout(drop))
            for _ in range(n_layers)
        ])
        self.norms = nn.ModuleList([nn.LayerNorm(d_model) for _ in range(n_layers)])
        self.head = nn.Linear(d_model, self.horizon)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)
        self.lr_down = nn.Linear(self.length, rank, bias=False)
        self.lr_up = nn.Linear(rank, self.horizon, bias=False)
        nn.init.normal_(self.lr_down.weight, 0.0, 0.02)
        nn.init.zeros_(self.lr_up.weight)
        if self.allow_shrink:
            self.shrink_logit = nn.Parameter(torch.full((1, 1, self.horizon), 2.2))
            self.scale_damp = nn.Parameter(torch.tensor(1.5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        raw = x.transpose(1, 2).contiguous().float()
        B, C, _ = raw.shape
        med_full, med_rec, scale, _ = _robust_stats(raw, self.rec_win, self.min_scale)
        g_in = torch.sigmoid(self.rec_mix_logit)
        base_in = g_in * med_rec + (1.0 - g_in) * med_full
        z = self.clip_tau * torch.tanh(((raw - base_in) / scale) / self.clip_tau)

        h = self.enc(z)
        for sp, qp, fu, nm in zip(self.core_scores, self.core_query, self.fusers, self.norms):
            if C > 1:
                a = sp(h).softmax(dim=1)
                cores = torch.einsum("bcm,bcd->bmd", a, h)
                q = qp(h).softmax(dim=-1)
                ctx = torch.einsum("bcm,bmd->bcd", q, cores)
            else:
                ctx = h
            h = nm(h + fu(torch.cat((h, ctx), dim=-1)))
        cyc = _weekly_median_cycle(z, self.period, self.horizon)
        y_z = self.cyc_w.tanh() * cyc + self.head(h) + self.lr_up(self.lr_down(z))
        y_z = self.clip_tau * torch.tanh(y_z / self.clip_tau)

        g_h = torch.sigmoid(self.rec_mix_logit + self.rec_mix_h)
        level = g_h * med_rec + (1.0 - g_h) * med_full
        if self.allow_shrink:
            y = torch.sigmoid(self.shrink_logit) * level + torch.sigmoid(self.scale_damp) * scale * y_z
        else:
            y = level + scale * y_z
        return y.transpose(1, 2).contiguous()


class HurdleMaskedSparseLagNet(nn.Module):
    """Fuses Law #5 (Zero-Outage Hurdle) + Law #8 (Sparse Multi-Week Echoes) + Law #10 (Strict Full-Echo option).

    100% pure FP32 deterministic & strictly causal. Fast O(K * H * C) `forward_from_series(series, origins)`:
      - Gathers trailing dense window `l_dense` plus `K` sparse exact same-weekday-same-phase
        windows `[o - w*week_len : o - w*week_len + H]` (every index strictly `< o` since `w*week_len >= H`).
      - Masks exact floor-value dropouts (`x <= z_floor + 1e-4`, detected strictly inside `train[:train_end]`)
        OUT of BOTH daily & sparse multi-week echo banks, plus optional causal availability mask
        `avail_k = (o >= w*week_len)` during early training rows. When a sensor was dead 1–2 weeks ago,
        live readings from 3–6 weeks ago cleanly fill the exact weekday traffic profile!
      - Matched multi-week outage-aware survival head (`E[Y] = p_live * y_live + (1 - p_live) * z_floor`)
        with 3-timescale exponential recovery decay (`~2h, ~1d, ~5d`), historical same-weekday live rate,
        and spatial cross-sensor Star outage context (co-occurring trunk dropouts).
    """

    def __init__(self, seq_len: int, horizon: int, channels: int, cfg: dict):
        super().__init__()
        self.H = int(horizon)
        self.C = int(channels)
        self.P = int(cfg.get("period", 288))
        self.week_len = int(cfg.get("week_len", 7 * self.P if self.P >= 24 else self.P))
        self.l_dense = int(cfg.get("l_dense", 1008))
        raw_weeks = tuple(int(w) for w in cfg.get("weeks", (1, 2, 3, 4, 5, 6)))
        # Strict causality: every gathered echo index o - w*week_len + (H - 1) <= o - 1  <=>  w*week_len >= H
        self.weeks = tuple(w for w in raw_weeks if w * self.week_len >= self.H)
        self.K = len(self.weeks)
        self.causal_mask = bool(cfg.get("causal_mask", True))
        self.max_req = max([self.l_dense] + [w * self.week_len for w in self.weeks])
        self.min_origin = self.l_dense if self.causal_mask else self.max_req
        self.L = max(int(seq_len), self.max_req)
        self.norm_mode = str(cfg.get("norm_mode", "revin"))  # "revin" | "center" | "none"
        self.echo_align = str(cfg.get("echo_align", "delta"))  # "delta" | "none"
        self.min_zero_frac = float(cfg.get("min_zero_frac", 0.01))
        self.periodic_hurdle = bool(cfg.get("periodic_hurdle", True))
        self.spatial_hurdle = bool(cfg.get("spatial_hurdle", True))

        d = int(cfg.get("d_model", 128))
        M = int(cfg.get("n_cores", 8))
        n_layers = int(cfg.get("n_layers", 2))
        drop = float(cfg.get("dropout", 0.22))
        rank = int(cfg.get("rank", 64))

        self.n_days = max(1, min(7, self.l_dense // self.P))
        self.day_logits = nn.Parameter(torch.linspace(0.6, -0.4, self.n_days))
        self.week_logits = nn.Parameter(torch.linspace(0.6, -0.6, max(1, self.K)))
        self.mix_dw = nn.Parameter(torch.tensor(0.5 if self.K > 0 else -6.0))
        self.smooth_k = nn.Parameter(torch.tensor([-2.3, -0.9, 0.0, -0.9, -2.3]))
        self.anc_scale = nn.Parameter(torch.ones(1, self.C, 1))
        self.anc_bias = nn.Parameter(torch.zeros(1, self.C, 1))

        # Precompute relative offset indices for single fused gather:
        # dense: [-l_dense .. -1], plus for each w in weeks: [-w*week_len .. -w*week_len + H - 1]
        offs = list(range(-self.l_dense, 0))
        for w in self.weeks:
            st = -w * self.week_len
            offs.extend(range(st, st + self.H))
        self.register_buffer("gather_offs", torch.tensor(offs, dtype=torch.long), persistent=False)
        if self.K > 0:
            self.register_buffer("req_offs", torch.tensor([w * self.week_len for w in self.weeks], dtype=torch.long), persistent=False)
        else:
            self.register_buffer("req_offs", torch.zeros(0, dtype=torch.long), persistent=False)

        # Buffers bound strictly from train[:train_end]
        self.register_buffer("z_floor", torch.full((1, self.C, 1), -1e9))
        self.register_buffer("has_floor", torch.zeros(1, self.C, 1))
        self.register_buffer("live_mean_tr", torch.zeros(1, self.C, 1))
        self.register_buffer("base_live_logit", torch.full((1, self.C, 1), 6.0))

        # Live-trajectory Multi-Core Star residual + low-rank linear + recent anomaly AR
        A = min(self.P, self.l_dense)
        self.A = A
        self.enc = nn.Linear(self.l_dense + A + self.H, d)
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
        self.lr_down = nn.Linear(self.l_dense, rank, bias=False)
        self.lr_up = nn.Linear(rank, self.H, bias=False)
        nn.init.zeros_(self.lr_up.weight)
        self.anom_ar = nn.Linear(A, self.H, bias=False)
        nn.init.zeros_(self.anom_ar.weight)

        # Multi-timescale causal Hurdle survival head
        # Local features: [l1, l6, l24, l96, l288, l_dense_mean, dead_now, wk_live_mean]
        self.hurdle_f = 8
        self.hurdle_mlp = nn.Sequential(
            nn.Linear(self.hurdle_f, 32),
            nn.GELU(),
            nn.Linear(32, self.H),
        )
        nn.init.zeros_(self.hurdle_mlp[-1].weight)
        nn.init.zeros_(self.hurdle_mlp[-1].bias)
        # 3-timescale exponential outage recovery decay (~2h, ~1d, ~5d)
        self.dead_init_w = nn.Parameter(torch.tensor([0.8, 1.2, 0.5]))
        self.dead_log_tau = nn.Parameter(torch.tensor([math.log(24.0), math.log(288.0), math.log(1440.0)]))
        self.register_buffer("h_steps", torch.arange(1, self.H + 1, dtype=torch.float32).view(1, 1, 1, self.H), persistent=False)
        if self.periodic_hurdle:
            self.per_day_w = nn.Parameter(torch.tensor(0.5))
            self.per_wk_w = nn.Parameter(torch.tensor(0.5))
            self.per_live_b = nn.Parameter(torch.tensor(0.0))
        if self.spatial_hurdle:
            # Lightweight cross-sensor outage broadcast (captures co-occurring trunk outages)
            self.sp_out_proj = nn.Linear(self.hurdle_f, 16)
            self.sp_out_score = nn.Linear(16, 4)
            self.sp_out_query = nn.Linear(16, 4)
            self.sp_out_head = nn.Linear(16, self.H)
            nn.init.zeros_(self.sp_out_head.weight)
            nn.init.zeros_(self.sp_out_head.bias)
        self.aux_loss = None

    def bind_train_stats(self, z_train: torch.Tensor) -> None:
        z = z_train.detach().float()
        z_min = z.min(dim=0).values
        is_min = (z <= z_min.unsqueeze(0) + 1e-4)
        frac = is_min.float().mean(dim=0)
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

    def _smooth_1d(self, sig: torch.Tensor, circular: bool = False) -> torch.Tensor:
        kw = self.smooth_k.softmax(0)
        if circular:
            return (
                kw[0] * torch.roll(sig, 2, dims=-1)
                + kw[1] * torch.roll(sig, 1, dims=-1)
                + kw[2] * sig
                + kw[3] * torch.roll(sig, -1, dims=-1)
                + kw[4] * torch.roll(sig, -2, dims=-1)
            )
        p = F.pad(sig, (2, 2), mode="replicate")
        return (
            kw[0] * p[..., :-4]
            + kw[1] * p[..., 1:-3]
            + kw[2] * p[..., 2:-2]
            + kw[3] * p[..., 3:-1]
            + kw[4] * p[..., 4:]
        )

    def _run_core(self, xd: torch.Tensor, xw: torch.Tensor | None, avail_w: torch.Tensor | None) -> torch.Tensor:
        # xd: [B, C, l_dense], xw: [B, C, K, H] or None, avail_w: [B, 1, K, 1] or None
        B, C, L = xd.shape
        P, H = self.P, self.H
        live_d = torch.where(self.has_floor > 0.5, (xd > self.z_floor + 1e-4).float(), torch.ones_like(xd))
        l_cnt = live_d.sum(dim=-1, keepdim=True)
        w_lmean = torch.where(
            l_cnt > 0.5,
            (xd * live_d).sum(dim=-1, keepdim=True) / l_cnt.clamp_min(1.0),
            self.live_mean_tr.expand(B, C, 1),
        )

        # Outage-masked trailing daily cycle [B, C, P]
        dw = self.day_logits.softmax(0)
        d_num = xd.new_zeros((B, C, P))
        d_den = xd.new_zeros((B, C, P))
        for d_i in range(1, self.n_days + 1):
            st = L - d_i * P
            sl_x = xd[:, :, st : st + P]
            sl_m = live_d[:, :, st : st + P]
            d_num = d_num + dw[d_i - 1] * (sl_x * sl_m)
            d_den = d_den + dw[d_i - 1] * sl_m
        day_cyc = torch.where(d_den > 1e-4, d_num / d_den.clamp_min(1e-4), w_lmean.expand(B, C, P))
        day_cyc_s = self._smooth_1d(day_cyc, circular=True)
        reps_d = (H + P - 1) // P
        day_anc = day_cyc_s.repeat(1, 1, reps_d)[:, :, :H]
        day_live_h = d_den.repeat(1, 1, reps_d)[:, :, :H]  # [B, C, H] in [0, 1]

        # Outage-masked sparse multi-week exact same-weekday echo bank [B, C, H]
        if self.K > 0 and xw is not None and avail_w is not None:
            live_w = torch.where(
                self.has_floor.unsqueeze(2) > 0.5,
                (xw > self.z_floor.unsqueeze(2) + 1e-4).float(),
                torch.ones_like(xw),
            )  # [B, C, K, H]
            ww = self.week_logits[:self.K].softmax(0).view(1, 1, self.K, 1) * avail_w  # [B, 1, K, 1]
            ww_avail_sum = ww.sum(dim=2).clamp_min(1e-4)  # [B, 1, 1]
            if self.echo_align == "delta":
                # Shift-invariant level alignment per echo window (using live readings only)
                cnt_k = live_w.sum(dim=-1, keepdim=True)
                mu_k = torch.where(cnt_k > 0.5, (xw * live_w).sum(dim=-1, keepdim=True) / cnt_k.clamp_min(1.0), w_lmean.unsqueeze(2))
                xw_aligned = (xw - mu_k) + w_lmean.unsqueeze(2)
            else:
                xw_aligned = xw
            m_eff = ww * live_w
            w_den = m_eff.sum(dim=2)  # [B, C, H]
            w_num = (m_eff * xw_aligned).sum(dim=2)
            wk_raw = torch.where(w_den > 1e-4, w_num / w_den.clamp_min(1e-4), day_anc)
            wk_anc = self._smooth_1d(wk_raw, circular=False)
            g_w = torch.sigmoid(self.mix_dw)
            # Only blend weekly anchor where at least one echo week is live & available
            has_wk = (w_den > 1e-4).float()
            anc_raw = has_wk * (g_w * wk_anc + (1.0 - g_w) * day_anc) + (1.0 - has_wk) * day_anc
            wk_live_h = (w_den / ww_avail_sum).clamp(0.0, 1.0)
            wk_live_mean = wk_live_h.mean(dim=-1, keepdim=True)
        else:
            anc_raw = day_anc
            wk_live_h = day_live_h
            wk_live_mean = live_d.mean(dim=-1, keepdim=True)

        # Impute dead dense readings cleanly using daily live cycle
        reps_l = (L + P - 1) // P
        hist_fill = day_cyc_s.repeat(1, 1, reps_l)[:, :, -L:]
        x_imp = live_d * xd + (1.0 - live_d) * hist_fill

        if self.norm_mode == "none":
            mu = xd.new_zeros((B, C, 1))
            std = xd.new_ones((B, C, 1))
        elif self.norm_mode == "center":
            mu = w_lmean
            std = xd.new_ones((B, C, 1))
        else:
            mu = w_lmean
            l_var = ((x_imp - mu).square() * live_d).sum(dim=-1, keepdim=True) / l_cnt.clamp_min(1.0)
            std = torch.where(l_cnt > 4.0, (l_var + 1e-4).sqrt(), xd.new_ones((B, C, 1)))

        z = (x_imp - mu) / std
        anc_z = (anc_raw - mu) / std
        anchor = self.anc_scale * anc_z + self.anc_bias
        anom = (x_imp[:, :, -self.A :] - hist_fill[:, :, -self.A :]) / std

        h = self.drop(F.gelu(self.enc(torch.cat((z, anom, anchor), dim=-1))))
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
        y_live = mu + y_live_z * std

        # Multi-timescale + spatial + periodic causal Hurdle survival head
        l1 = live_d[:, :, -1:]
        l6 = live_d[:, :, -min(6, L) :].mean(dim=-1, keepdim=True)
        l24 = live_d[:, :, -min(24, L) :].mean(dim=-1, keepdim=True)
        l96 = live_d[:, :, -min(96, L) :].mean(dim=-1, keepdim=True)
        l288 = live_d[:, :, -min(288, L) :].mean(dim=-1, keepdim=True)
        lall = live_d.mean(dim=-1, keepdim=True)
        dead_now = 1.0 - l1
        h_feat = torch.cat((l1, l6, l24, l96, l288, lall, dead_now, wk_live_mean), dim=-1)  # [B, C, 8]

        taus = F.softplus(self.dead_log_tau).clamp_min(4.0).view(1, 1, 3, 1)
        ws = F.softplus(self.dead_init_w).view(1, 1, 3, 1)
        decay_sum = (ws * torch.exp(-self.h_steps / taus)).sum(dim=2)  # [1, 1, H]
        logit_live = self.base_live_logit - dead_now * decay_sum + self.hurdle_mlp(h_feat)
        if self.periodic_hurdle:
            pd = day_live_h.clamp(1e-3, 1.0 - 1e-3)
            pw = wk_live_h.clamp(1e-3, 1.0 - 1e-3)
            logit_live = (
                logit_live
                + F.softplus(self.per_day_w) * torch.log(pd / (1.0 - pd))
                + F.softplus(self.per_wk_w) * torch.log(pw / (1.0 - pw))
                + self.per_live_b
            )
        if self.spatial_hurdle and C > 1:
            hs = F.gelu(self.sp_out_proj(h_feat))
            sa = self.sp_out_score(hs).softmax(dim=1)
            sc = torch.einsum("bcm,bcd->bmd", sa, hs)
            sq = self.sp_out_query(hs).softmax(dim=-1)
            sctx = torch.einsum("bcm,bmd->bcd", sq, sc)
            logit_live = logit_live + self.sp_out_head(sctx)

        p_live = torch.sigmoid(logit_live)
        y_hurdle = p_live * y_live + (1.0 - p_live) * self.z_floor
        y_out = torch.where(self.has_floor > 0.5, y_hurdle, y_live)
        return y_out.transpose(1, 2).contiguous()

    def forward_from_series(self, series: torch.Tensor, origins: torch.Tensor) -> torch.Tensor:
        # series: [T, C], origins: [B]
        idx = (origins.unsqueeze(1) + self.gather_offs.unsqueeze(0)).clamp_min(0)  # [B, l_dense + K*H]
        g = series[idx].transpose(1, 2).contiguous().float()  # [B, C, l_dense + K*H]
        xd = g[:, :, : self.l_dense]
        if self.K > 0:
            xw = g[:, :, self.l_dense :].view(origins.shape[0], self.C, self.K, self.H)
            avail_w = (origins.unsqueeze(1) >= self.req_offs.unsqueeze(0)).float().view(origins.shape[0], 1, self.K, 1)
        else:
            xw, avail_w = None, None
        return self._run_core(xd, xw, avail_w)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Standard full-window fallback [B, L, C] where L >= max_req
        xc = x.transpose(1, 2).contiguous().float()
        B, C, L = xc.shape
        xd = xc[:, :, -self.l_dense :]
        if self.K > 0:
            slices = []
            for w in self.weeks:
                st = L - w * self.week_len
                slices.append(xc[:, :, st : st + self.H])
            xw = torch.stack(slices, dim=2)
            avail_w = xc.new_ones((B, 1, self.K, 1))
        else:
            xw, avail_w = None, None
        return self._run_core(xd, xw, avail_w)


class CausalFIREmpiricalBayesDriftNet(nn.Module):
    """Law #13: Closed-form per-channel Empirical-Bayes (block James-Stein) shrinkage drift
    + exact CausalFIRProjector DAG rollout (100% pure-FP32 deterministic, zero test leakage).

    Fits strictly inside `z_train = series[:train_end]`:
    - Estimates per-channel drift and its autocorrelation/regime-shift robust standard error
      across non-overlapping chronological blocks (either fixed `n_blocks` of 1-step increments
      or `block_h`-step displacement blocks).
    - Applies per-channel James-Stein shrinkage `s_c = (t_c^2 / (t_c^2 + prior_k)) * cons_c`
      (or positive-part `max(0, 1 - prior_k / (t_c^2 + eps))`), plus optional per-channel
      adaptive or global Gardner-McKenzie horizon damping `tau_c * (1 - exp(-h / tau_c))`.
    - High-SNR secular-trend channels (consistent sign across all training blocks) retain
      `s_c -> 1.0`; cyclical / regime-switching / low-SNR channels shrink automatically to
      `s_c -> 0.0` (exact martingale `x[-1]`).
    """
    is_closed_form = True

    def __init__(self, seq_len: int, horizon: int, channels: int, cfg: dict):
        super().__init__()
        from .causal_fir import CausalFIRProjector
        self.L = int(seq_len)
        self.H = int(horizon)
        self.C = int(channels)
        self.prior_k = float(cfg.get("prior_k", 4.0))
        self.n_blocks = int(cfg.get("n_blocks", 5))
        self.use_h_blocks = bool(cfg.get("use_h_blocks", False))
        self.pos_part = bool(cfg.get("pos_part", False))
        self.sign_power = float(cfg.get("sign_power", 0.0))
        self.alpha_scale = float(cfg.get("alpha_scale", 1.0))
        self.drift_tau = float(cfg.get("drift_tau", 0.0))  # 0 => linear; >0 => global tau
        self.adaptive_tau = bool(cfg.get("adaptive_tau", False))
        self.use_block_median = bool(cfg.get("use_block_median", False))
        self.tail_frac = float(cfg.get("tail_frac", 1.0))       # <1.0 uses tail mean for magnitude, full train for SNR
        self.geom_k = float(cfg.get("geom_k", 0.0))             # >0 enables EB-shrunk affine/geometric rate dz = a + r*z
        self.geom_mode = str(cfg.get("geom_mode", "pos"))       # "pos" (compounding) | "both" (pos + OU mean-rev)
        self.max_rh = float(cfg.get("max_rh", 0.25))            # caps |r_eff| * H to prevent explosive blowup
        self.ema_k = int(cfg.get("ema_k", 1))
        self.use_fir = bool(cfg.get("use_fir", True))
        self.rel_tol = float(cfg.get("rel_tol", 0.02))
        self.fir = CausalFIRProjector(self.L, self.H, self.C, max_w=min(32, self.L), rel_tol=self.rel_tol)
        self.register_buffer("eff_drift", torch.zeros(self.C))
        self.register_buffer("eff_rate", torch.zeros(self.C))
        self.register_buffer("z_ref", torch.zeros(self.C))
        self.register_buffer("chan_tau", torch.zeros(self.C))
        self.register_buffer("steps", torch.arange(1, self.H + 1, dtype=torch.float32).view(1, self.H, 1))
        self.dummy = nn.Parameter(torch.zeros(1), requires_grad=False)

    def fit_closed_form(self, z_train: torch.Tensor) -> None:
        import numpy as np
        self.fir.bind_train_stats(z_train)
        if not self.use_fir:
            self.fir.has_fir = False
        z_np = z_train.detach().cpu().numpy().astype(np.float64)
        T, C = z_np.shape
        dev = self.eff_drift.device
        if T < 12:
            self.eff_drift = torch.zeros(C, dtype=torch.float32, device=dev)
            self.chan_tau = torch.full((C,), self.drift_tau, dtype=torch.float32, device=dev)
            return
        dz = np.diff(z_np, axis=0)  # [T-1, C]
        if self.use_h_blocks:
            b_len = max(8, min(self.H, (T - 1) // 4))
            K = max(3, (T - 1) // b_len)
        else:
            K = max(3, min(self.n_blocks, (T - 1) // 8))
        edges = np.linspace(0, len(dz), K + 1, dtype=int)
        b_means = np.stack([dz[edges[i]:edges[i + 1]].mean(axis=0) for i in range(K)], axis=0)  # [K, C]
        mu = np.median(b_means, axis=0) if self.use_block_median else dz.mean(axis=0)
        b_std = b_means.std(axis=0, ddof=1)
        se = b_std / math.sqrt(float(K)) + 1e-10
        t2 = (mu / se) ** 2
        if self.pos_part:
            shrink = np.maximum(0.0, 1.0 - self.prior_k / (t2 + 1e-12))
        else:
            shrink = t2 / (t2 + max(self.prior_k, 1e-6))
        if self.sign_power > 0.0:
            cons = np.abs(np.sign(b_means).mean(axis=0)) ** self.sign_power
            shrink = shrink * cons
        shrink = np.clip(shrink, 0.0, 1.0)
        if 0.0 < self.tail_frac < 1.0:
            n_tail = max(16, int(round(self.tail_frac * len(dz))))
            mu_tail = dz[-n_tail:].mean(axis=0)
            # Only adopt tail magnitude when it agrees in sign with full-train mean (else fall back to full mean)
            same_sign = (mu_tail * mu) > 0.0
            mu_use = np.where(same_sign, mu_tail, mu)
        else:
            mu_use = mu
        eff = self.alpha_scale * shrink * mu_use
        r_eff = np.zeros(C, dtype=np.float64)
        z_ref = np.zeros(C, dtype=np.float64)
        if self.geom_k > 0.0 and len(dz) >= 40:
            # Exact EB-shrunk affine drift dz_t = mu + r * (z_t - z_mean) fitted on strictly causal train[:T].
            z_prev = z_np[:-1]
            zm = z_prev.mean(axis=0)
            zc = z_prev - zm
            # Per-block OLS slopes to estimate regime-shift-robust t-stat of r_c
            b_rs = []
            for i in range(K):
                s, e = edges[i], edges[i + 1]
                zb = z_prev[s:e] - z_prev[s:e].mean(axis=0)
                db = dz[s:e] - dz[s:e].mean(axis=0)
                denom = (zb * zb).sum(axis=0) + 1e-8
                b_rs.append((zb * db).sum(axis=0) / denom)
            b_rs = np.stack(b_rs, axis=0)
            r_full = (zc * (dz - dz.mean(axis=0))).sum(axis=0) / ((zc * zc).sum(axis=0) + 1e-8)
            r_se = b_rs.std(axis=0, ddof=1) / math.sqrt(float(K)) + 1e-10
            r_t2 = (r_full / r_se) ** 2
            r_cons = np.abs(np.sign(b_rs).mean(axis=0))
            r_shrink = (r_t2 / (r_t2 + self.geom_k)) * r_cons
            if self.geom_mode == "pos":
                r_full = np.maximum(0.0, r_full)
                # Also require positive drift correlation (consistent compounding)
                r_shrink = r_shrink * shrink
            max_r = self.max_rh / max(float(self.H), 1.0)
            r_eff = np.clip(self.alpha_scale * r_shrink * r_full, -max_r, max_r)
            z_ref = zm
        if self.adaptive_tau and self.drift_tau > 0.0:
            # High-SNR channels (shrink -> 1) get large tau (nearly linear); low-SNR stay tightly damped.
            tau_c = self.drift_tau / np.clip(1.0 - 0.92 * shrink, 0.08, 1.0)
        else:
            tau_c = np.full(C, self.drift_tau, dtype=np.float64)
        self.eff_drift = torch.tensor(eff, dtype=torch.float32, device=dev)
        self.eff_rate = torch.tensor(r_eff, dtype=torch.float32, device=dev)
        self.z_ref = torch.tensor(z_ref, dtype=torch.float32, device=dev)
        self.chan_tau = torch.tensor(tau_c, dtype=torch.float32, device=dev)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.ema_k <= 1:
            anc = x[:, -1:, :]
        else:
            k = min(self.ema_k, x.shape[1])
            anc = x[:, -k:, :].mean(dim=1, keepdim=True)
        if self.drift_tau > 0.0:
            tau = self.chan_tau.view(1, 1, self.C).clamp_min(1e-3)
            sh = tau * (-torch.expm1(-self.steps / tau))
        else:
            sh = self.steps
        if self.geom_k > 0.0:
            # Continuous-time exact affine SDE step: dy(s) = (eff_drift + r*(anc - z_ref)) * (exp(r*s) - 1)/r
            r = self.eff_rate.view(1, 1, self.C)
            local_mu = self.eff_drift.view(1, 1, self.C) + r * (anc - self.z_ref.view(1, 1, self.C))
            rs = (r * sh).clamp(-2.0, 2.0)
            ratio = torch.where(r.abs() > 1e-6, torch.expm1(rs) / torch.where(r.abs() > 1e-6, r, torch.ones_like(r)), sh)
            y = anc + ratio * local_mu
        else:
            y = anc + sh * self.eff_drift.view(1, 1, self.C)
        return self.fir.project(x, y)


class RobustMedianRevINWrappedNet(nn.Module):
    """Law #9b x Law #12b: 50%-breakdown exact shift-equivariant Median/MAD RevIN
    (strictly allow_shrink=False) + soft-tanh winsorization + weekly median cycle residual,
    wrapping ANY nonlinear multivariate backbone (SparseSpectralGatedDUET,
    LowRankSpectralDUETNet, FrequencyDecomposedRevINNet, InvertedChannelFormerNet,
    MultiScalePatchMixerNet, HorizonGatedOrthoDualTower, RevINStarChannelMixer).

    Blocks transient impulses BEFORE inner FFT/attention layers and eliminates trend
    midpoint lag via horizon-dependent recent-vs-full median blending while preserving
    exact shift equivariance |f(x+c) - (f(x)+c)| ~ 1e-5 in FP32.
    """

    def __init__(self, length: int, horizon: int, channels: int, cfg: dict):
        super().__init__()
        from .registry import build_backbone as _build_inner_backbone

        self.length = int(length)
        self.horizon = int(horizon)
        self.channels = int(channels)
        self.period = max(1, int(cfg.get("period", 24)))
        self.rec_win = int(cfg.get("rec_win", 48))
        self.min_scale = float(cfg.get("min_scale", 0.25))
        self.clip_tau = float(cfg.get("clip_tau", 6.0))
        inner_fam = str(cfg["inner_family"])
        inner_cfg = dict(cfg["inner_config"])
        self.inner = _build_inner_backbone(inner_fam, self.length, self.horizon, self.channels, inner_cfg)

        self.rec_mix_logit = nn.Parameter(torch.tensor(float(cfg.get("init_rec_logit", 1.5))))
        self.rec_mix_h = nn.Parameter(torch.zeros(1, 1, self.horizon))
        self.cyc_w = nn.Parameter(torch.tensor(0.25))
        self.inner_scale = nn.Parameter(torch.tensor(1.0))

    def get_aux_loss(self):
        return self.inner.get_aux_loss() if hasattr(self.inner, "get_aux_loss") else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        raw = x.transpose(1, 2).contiguous().float()  # [B, C, L]
        med_full, med_rec, scale, _ = _robust_stats(raw, self.rec_win, self.min_scale)
        g_in = torch.sigmoid(self.rec_mix_logit)
        base_in = g_in * med_rec + (1.0 - g_in) * med_full
        z_raw = (raw - base_in) / scale
        z = self.clip_tau * torch.tanh(z_raw / self.clip_tau)  # [B, C, L]

        y_inner = self.inner(z.transpose(1, 2).contiguous()).transpose(1, 2).contiguous().float()
        cyc = _weekly_median_cycle(z, self.period, self.horizon)
        y_z = self.cyc_w.tanh() * cyc + self.inner_scale * y_inner
        y_z = self.clip_tau * torch.tanh(y_z / self.clip_tau)

        g_h = torch.sigmoid(self.rec_mix_logit + self.rec_mix_h)
        level = g_h * med_rec + (1.0 - g_h) * med_full
        y = level + scale * y_z
        return y.transpose(1, 2).contiguous()


class SparseEchoSpectralDUETNet(_SparseMultiScaleBase):
    """End-to-end fusion of our two strongest multivariate families:
    1) Law #8 Causal Sparse Multi-Week + Annual Echo Anchor (_SparseMultiScaleBase:
       exact phase-aligned delta echoes, 5-tap smoother, horizon-modulated lag softmax, YoY anomaly)
    2) SparseSpectralGatedDUET 5-Expert Top-K=3 Spectral-FFT MoE + Spectral-Gated SparseChannelMix
       (implemented with zero-sync dense top-k masking for 100% FP32 CUDA determinism & 2x GPU speed)
    3) Horizon-Gated Echo-vs-DUET blending (short horizons rely on spectral DUET; long horizons
       leverage multi-week/annual echoes) + exact RevIN shift equivariance.
    """

    def __init__(self, length: int, horizon: int, channels: int, cfg: dict):
        super().__init__(length, horizon, channels, cfg)
        from .custom_models import SeasonalExpert, SparseChannelMix, HorizonReadout, spectrum

        self._spectrum = spectrum
        self.num_experts = int(cfg.get("num_experts", 5))
        self.k = min(int(cfg.get("k", 3)), self.num_experts)
        width = int(cfg.get("d_model", 64))
        self.bins = min(int(cfg.get("spectral_bins", 12)), self.l_dense // 2 + 1)
        self.noisy = bool(cfg.get("noisy", True))
        self.recent = min(self.l_dense, 16)
        router_width = self.recent + self.bins
        self.router = nn.Linear(router_width, self.num_experts)
        self.noise = nn.Linear(router_width, self.num_experts) if self.noisy else None
        if self.noise is not None:
            nn.init.zeros_(self.noise.weight)
            nn.init.constant_(self.noise.bias, -2.0)

        sizes = (3, 7, 15, 25, 49)[: self.num_experts]
        self.experts = nn.ModuleList(
            SeasonalExpert(self.l_dense, width, min(self.l_dense, sz), self.bins if i % 2 else 0)
            for i, sz in enumerate(sizes)
        )
        echo_in = self.horizon + self.anom_len + self.yoy_len
        self.echo_enc = nn.Sequential(
            nn.Linear(echo_in, width),
            nn.GELU(),
            nn.Dropout(float(cfg.get("dropout", 0.25))),
            nn.Linear(width, width),
        )
        nn.init.zeros_(self.echo_enc[-1].weight)
        nn.init.zeros_(self.echo_enc[-1].bias)

        self.mix = None if bool(cfg.get("ci_only", False)) else SparseChannelMix(
            self.channels, width, int(cfg.get("rank", 8)), int(cfg.get("neighbors", 3)), self.bins
        )
        self.use_star = bool(cfg.get("use_star", False))
        if self.use_star and self.channels > 1:
            n_cores = int(cfg.get("n_cores", 8))
            self.st_sp = nn.Linear(width, n_cores)
            self.st_qp = nn.Linear(width, n_cores)
            self.st_fu = nn.Sequential(
                nn.Linear(2 * width, width), nn.GELU(), nn.Dropout(float(cfg.get("dropout", 0.25))), nn.Linear(width, width)
            )
            nn.init.zeros_(self.st_fu[-1].weight)
            nn.init.zeros_(self.st_fu[-1].bias)
            self.st_nm = nn.LayerNorm(width)

        self.use_graph_attn = bool(cfg.get("use_graph_attn", False)) and self.channels > 1
        if self.use_graph_attn:
            g_heads = int(cfg.get("heads", 4))
            g_layers = int(cfg.get("n_layers", 2))
            topo_r = min(int(cfg.get("topo_rank", 16)), self.channels)
            self.g_blocks = nn.ModuleList([_GraphAttnBlock(width, g_heads, float(cfg.get("dropout", 0.25))) for _ in range(g_layers)])
            self.g_topo_u = nn.Parameter(torch.empty(g_heads, self.channels, topo_r))
            self.g_topo_v = nn.Parameter(torch.empty(g_heads, self.channels, topo_r))
            nn.init.normal_(self.g_topo_u, 0.0, (topo_r ** -0.5) * 0.2)
            nn.init.normal_(self.g_topo_v, 0.0, (topo_r ** -0.5) * 0.2)
            self.g_spec_q = nn.Linear(self.bins, g_heads * topo_r, bias=False)
            self.g_spec_k = nn.Linear(self.bins, g_heads * topo_r, bias=False)
            self.g_heads = g_heads
            self.g_topo_r = topo_r
            self.g_spec_scale = nn.Parameter(torch.tensor(0.25))

        self.dropout = nn.Dropout(float(cfg.get("dropout", 0.30)))
        self.readout = HorizonReadout(width, self.horizon, float(cfg.get("fc_dropout", 0.12)))
        self.anom_ar = nn.Linear(self.anom_len, self.horizon, bias=False)
        nn.init.zeros_(self.anom_ar.weight)
        # Per-horizon echo gate initialized smoothly around ~0.5..0.75 (higher weight on echo at longer h)
        self.echo_gate_h = nn.Parameter(torch.linspace(0.0, 1.0, self.horizon).view(1, 1, self.horizon))
        self.aux_loss = None

    def get_aux_loss(self):
        return self.aux_loss

    def _run_head(self, z_rec, anchor, anom, yoy_anom, mu, std) -> torch.Tensor:
        B, C, L = z_rec.shape
        series = z_rec.reshape(B * C, L)
        with torch.amp.autocast(device_type=z_rec.device.type, enabled=False):
            features = self._spectrum(series.float(), self.bins).abs().log1p()
        router_input = torch.cat((series[:, -self.recent:].float(), features), dim=-1)
        clean = self.router(router_input).float()
        logits = clean
        if self.training and self.noise is not None:
            deviation = F.softplus(self.noise(router_input).float()) + 1e-3
            logits = clean + torch.randn_like(clean) * deviation

        cutoff, order = logits.topk(min(self.k + 1, self.num_experts), dim=-1)
        top_w = cutoff[:, : self.k].softmax(dim=-1)
        top_idx = order[:, : self.k]
        # Deterministic zero-sync dense top-k weights (mathematically identical to sparse MoE, 100% CUDA deterministic)
        w_full = (F.one_hot(top_idx, self.num_experts).to(top_w.dtype) * top_w.unsqueeze(-1)).sum(dim=1)

        # Weighted sum over the <=5 spectral experts
        hidden = sum(
            self.experts[e](series).float() * w_full[:, e : e + 1]
            for e in range(self.num_experts)
        )

        if self.training:
            importance = w_full.sum(dim=0)
            if self.noise is not None and self.k < self.num_experts:
                active = logits >= cutoff[:, self.k - 1 : self.k]
                threshold = torch.where(active, cutoff[:, self.k : self.k + 1], cutoff[:, self.k - 1 : self.k])
                load = (0.5 * (1.0 + torch.erf((clean - threshold) / (deviation * (2.0 ** 0.5))))).mean(0)
            else:
                load = (w_full > 0).float().mean(0)
            self.aux_loss = sum(v.var(unbiased=False) / (v.mean().square() + 1e-8) for v in (importance, load))
        else:
            self.aux_loss = clean.new_zeros(())

        hidden = hidden.view(B, C, -1)
        # Inject causal sparse echo + anomaly features into spectral representation
        echo_feats = [anchor, anom]
        if yoy_anom is not None:
            echo_feats.append(yoy_anom)
        hidden = hidden + self.echo_enc(torch.cat(echo_feats, dim=-1))

        if self.mix is not None:
            hidden = self.mix(hidden, features.view(B, C, self.bins))
        if self.use_star and C > 1:
            a = self.st_sp(hidden).softmax(dim=1)
            cores = torch.einsum("bcm,bcd->bmd", a, hidden)
            q = self.st_qp(hidden).softmax(dim=-1)
            ctx = torch.einsum("bcm,bmd->bcd", q, cores)
            hidden = self.st_nm(hidden + self.st_fu(torch.cat((hidden, ctx), dim=-1)))
        if self.use_graph_attn:
            spec_c = features.view(B, C, self.bins)
            sq = F.normalize(self.g_spec_q(spec_c).view(B, C, self.g_heads, self.g_topo_r).transpose(1, 2).float(), dim=-1, eps=1e-5)
            sk = F.normalize(self.g_spec_k(spec_c).view(B, C, self.g_heads, self.g_topo_r).transpose(1, 2).float(), dim=-1, eps=1e-5)
            topo_b = torch.matmul(self.g_topo_u, self.g_topo_v.transpose(-2, -1)).unsqueeze(0) + self.g_spec_scale * torch.matmul(sq, sk.transpose(-2, -1))
            for blk in self.g_blocks:
                hidden = blk(hidden, topo_b)

        y_duet = self.readout(self.dropout(hidden)).float()
        g_h = torch.sigmoid(self.echo_gate_h)
        y_z = g_h * anchor + y_duet + self.anom_ar(anom)
        return self.norm.denorm(y_z, mu, std).transpose(1, 2).contiguous()

    def forward_from_series(self, series: torch.Tensor, origins: torch.Tensor) -> torch.Tensor:
        return self._run_head(*self._extract_features_from_series(series, origins))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self._run_head(*self._extract_features_from_window(x))


def _make_pool_matrix(length: int, pool_k: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Deterministic exact average-pooling matrix [L, L_p] and piecewise-linear upsample [L_p, L]."""
    pk = max(1, min(int(pool_k), int(length)))
    lp = max(1, int(length) // pk)
    w_down = torch.zeros(length, lp, dtype=torch.float32)
    edges = [int(round(i * length / lp)) for i in range(lp + 1)]
    for j in range(lp):
        s, e = edges[j], max(edges[j] + 1, edges[j + 1])
        w_down[s:e, j] = 1.0 / float(e - s)
    w_up = _make_interp_matrix(lp, length)
    return w_down, w_up


def _make_interp_matrix(n_knots: int, target_len: int) -> torch.Tensor:
    """Deterministic exact piecewise-linear interpolation matrix [n_knots, target_len]."""
    k = max(1, int(n_knots))
    t = max(1, int(target_len))
    w = torch.zeros(k, t, dtype=torch.float32)
    if k == 1:
        w[0, :] = 1.0
        return w
    if k == t:
        return torch.eye(t, dtype=torch.float32)
    pos = torch.linspace(0.0, float(k - 1), t, dtype=torch.float32)
    lo = pos.floor().long().clamp(0, k - 2)
    frac = pos - lo.float()
    idx = torch.arange(t, dtype=torch.long)
    w[lo, idx] = 1.0 - frac
    w[lo + 1, idx] = frac
    return w


class MultiRateNHitsEchoNet(_SparseMultiScaleBase):
    """Hierarchical Multi-Rate Doubly-Residual Backcast-Forecast Stack (N-HiTS, Challu et al. AAAI 2023)
    fused with Law #8 causal sparse multi-week/annual echoes + Law #12b exact shift-equivariant
    Median/RevIN normalization + low-rank cross-channel residual mixing.

    Uses precomputed CUBLAS pooling and piecewise-linear interpolation matrices for 100% pure-FP32
    CUDA determinism and fast multi-scale frequency separation (coarse -> mid -> fine backcast subtraction).
    """

    def __init__(self, length: int, horizon: int, channels: int, cfg: dict):
        super().__init__(length, horizon, channels, cfg)
        d_model = int(cfg.get("d_model", 128))
        drop = float(cfg.get("dropout", 0.25))
        pool_cfg = cfg.get("pool_sizes")
        if pool_cfg is None:
            p0 = max(1, min(self.period, self.l_dense // 8))
            p1 = max(1, p0 // 4)
            pool_sizes = [p0, p1, 1]
        else:
            pool_sizes = [max(1, int(p)) for p in pool_cfg]

        knot_cfg = cfg.get("knot_divs")
        if knot_cfg is None:
            # Coarse stack uses fewest knots (smooth low-freq trend/season), fine stack uses full H knots
            n_knots = [
                max(4, min(self.horizon, self.horizon // 12)),
                max(8, min(self.horizon, self.horizon // 4)),
                self.horizon,
            ]
        else:
            n_knots = [max(2, min(self.horizon, self.horizon // max(1, int(d)))) for d in knot_cfg]
        if len(n_knots) != len(pool_sizes):
            n_knots = [self.horizon] * len(pool_sizes)

        self.n_stacks = len(pool_sizes)
        echo_dim = self.horizon + self.anom_len + self.yoy_len
        self.echo_proj = nn.Sequential(
            nn.Linear(echo_dim, d_model // 2),
            nn.GELU(),
            nn.Dropout(drop),
        )
        ch_rank = min(int(cfg.get("ch_rank", 16)), self.channels)
        self.use_ch_mix = (not bool(cfg.get("ci_only", False))) and (self.channels > 1)

        self.mlps = nn.ModuleList()
        self.b_heads = nn.ModuleList()
        self.f_heads = nn.ModuleList()
        self.ch_mixes = nn.ModuleList()
        for s, (pk, nk) in enumerate(zip(pool_sizes, n_knots)):
            wd, wu = _make_pool_matrix(self.l_dense, pk)
            wi = _make_interp_matrix(nk, self.horizon)
            self.register_buffer(f"pool_down_{s}", wd)
            self.register_buffer(f"pool_up_{s}", wu)
            self.register_buffer(f"interp_{s}", wi)
            lp = wd.shape[1]
            in_dim = lp + (d_model // 2 if s == 0 else 0)
            self.mlps.append(nn.Sequential(
                nn.Linear(in_dim, d_model),
                nn.LayerNorm(d_model),
                nn.GELU(),
                nn.Dropout(drop),
                nn.Linear(d_model, d_model),
                nn.LayerNorm(d_model),
                nn.GELU(),
                nn.Dropout(drop),
            ))
            bh = nn.Linear(d_model, lp) if s < self.n_stacks - 1 else nn.Identity()
            fh = nn.Linear(d_model, nk)
            nn.init.normal_(fh.weight, 0.0, 0.02 / float(self.n_stacks))
            nn.init.zeros_(fh.bias)
            self.b_heads.append(bh)
            self.f_heads.append(fh)
            if self.use_ch_mix:
                cm = nn.Sequential(
                    nn.Linear(self.channels, ch_rank, bias=False),
                    nn.GELU(),
                    nn.Dropout(drop),
                    nn.Linear(ch_rank, self.channels, bias=False),
                )
                nn.init.normal_(cm[-1].weight, 0.0, 0.01)
                self.ch_mixes.append(cm)
            else:
                self.ch_mixes.append(nn.Identity())

        self.anom_ar = nn.Linear(self.anom_len, self.horizon, bias=False)
        nn.init.zeros_(self.anom_ar.weight)
        self.echo_gate_h = nn.Parameter(torch.linspace(0.0, 1.0, self.horizon).view(1, 1, self.horizon))

    def _run_head(self, z_rec, anchor, anom, yoy_anom, mu, std) -> torch.Tensor:
        echo_feats = [anchor, anom]
        if yoy_anom is not None:
            echo_feats.append(yoy_anom)
        e_ctx = self.echo_proj(torch.cat(echo_feats, dim=-1))  # [B, C, d//2]

        res = z_rec.float()  # [B, C, L]
        y_sum = res.new_zeros((res.shape[0], res.shape[1], self.horizon))
        for s in range(self.n_stacks):
            wd = getattr(self, f"pool_down_{s}")
            wu = getattr(self, f"pool_up_{s}")
            wi = getattr(self, f"interp_{s}")
            r_p = torch.matmul(res, wd)  # [B, C, L_p]
            inp = torch.cat((r_p, e_ctx.float()), dim=-1) if s == 0 else r_p
            h = self.mlps[s](inp)  # [B, C, d]
            if self.use_ch_mix:
                h = h + self.ch_mixes[s](h.transpose(1, 2)).transpose(1, 2)
            if s < self.n_stacks - 1:
                b_p = self.b_heads[s](h)  # [B, C, L_p]
                res = res - torch.matmul(b_p, wu)
            f_k = self.f_heads[s](h)  # [B, C, n_knots]
            y_sum = y_sum + torch.matmul(f_k, wi)

        g_h = torch.sigmoid(self.echo_gate_h)
        y_z = g_h * anchor.float() + y_sum + self.anom_ar(anom.float())
        return self.norm.denorm(y_z, mu, std).transpose(1, 2).contiguous()

    def forward_from_series(self, series: torch.Tensor, origins: torch.Tensor) -> torch.Tensor:
        return self._run_head(*self._extract_features_from_series(series, origins))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self._run_head(*self._extract_features_from_window(x))


class _ModernTCNBlock(nn.Module):
    """Large-Kernel Structural-Reparam Depthwise Temporal Conv + Decoupled ConvFFN1 (temporal) + ConvFFN2 (variable)."""

    def __init__(self, d_model: int, channels: int, big_k: int, small_k: int,
                 ch_rank: int, use_ch_mix: bool, dropout: float):
        super().__init__()
        self.dw_big = nn.Conv1d(d_model, d_model, kernel_size=big_k, padding=big_k // 2, groups=d_model)
        self.dw_small = nn.Conv1d(d_model, d_model, kernel_size=small_k, padding=small_k // 2, groups=d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.ffn1 = nn.Sequential(
            nn.Linear(d_model, 2 * d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(2 * d_model, d_model),
            nn.Dropout(dropout),
        )
        self.use_ch_mix = use_ch_mix and channels > 1
        if self.use_ch_mix:
            self.norm2 = nn.LayerNorm(d_model)
            self.ffn2 = nn.Sequential(
                nn.Linear(channels, ch_rank, bias=False),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(ch_rank, channels, bias=False),
                nn.Dropout(dropout),
            )
            nn.init.normal_(self.ffn2[-2].weight, 0.0, 0.01)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, C, N_p, D]
        B, C, Np, D = x.shape
        h = x.reshape(B * C, Np, D).transpose(1, 2).contiguous()  # [B*C, D, Np]
        h = (self.dw_big(h) + self.dw_small(h)).transpose(1, 2).contiguous().view(B, C, Np, D)
        x = x + self.ffn1(self.norm1(h))
        if self.use_ch_mix:
            # Mix across C independently at each patch & feature dim
            v = self.norm2(x).permute(0, 2, 3, 1).contiguous()  # [B, Np, D, C]
            v = self.ffn2(v).permute(0, 3, 1, 2).contiguous()   # [B, C, Np, D]
            x = x + v
        return x


class ModernTCNEchoNet(_SparseMultiScaleBase):
    """Patched Large-Kernel Depthwise-Separable Temporal ConvNet (ModernTCN, Luo & Wang ICLR 2024)
    fused with Law #8 causal sparse multi-week/annual echoes + Law #12b exact shift-equivariant
    Median/RevIN normalization. Decouples large-kernel temporal convolutions (ConvFFN1) from
    low-rank cross-variable mixing (ConvFFN2).
    """

    def __init__(self, length: int, horizon: int, channels: int, cfg: dict):
        super().__init__(length, horizon, channels, cfg)
        d_model = int(cfg.get("d_model", 64))
        n_layers = int(cfg.get("n_layers", 2))
        drop = float(cfg.get("dropout", 0.25))
        fc_drop = float(cfg.get("fc_dropout", 0.12))
        p_len = min(int(cfg.get("patch_len", 8)), self.l_dense)
        stride = max(1, min(int(cfg.get("stride", max(1, p_len // 2))), p_len))
        self.patch_len = p_len
        self.stride = stride
        l_pad = self.l_dense + stride
        self.n_patches = (l_pad - p_len) // stride + 1

        big_k = min(int(cfg.get("big_k", 25)), max(3, self.n_patches))
        if big_k % 2 == 0:
            big_k = max(3, big_k - 1)
        small_k = min(int(cfg.get("small_k", 5)), big_k)
        if small_k % 2 == 0:
            small_k = max(1, small_k - 1)

        ch_rank = min(int(cfg.get("ch_rank", 16)), self.channels)
        use_ch_mix = not bool(cfg.get("ci_only", False))

        self.stem = nn.Sequential(nn.Linear(p_len, d_model), nn.LayerNorm(d_model))
        self.pos_emb = nn.Parameter(torch.zeros(1, 1, self.n_patches, d_model))
        nn.init.normal_(self.pos_emb, 0.0, 0.02)
        self.blocks = nn.ModuleList([
            _ModernTCNBlock(d_model, self.channels, big_k, small_k, ch_rank, use_ch_mix, drop)
            for _ in range(n_layers)
        ])
        self.out_norm = nn.LayerNorm(d_model)

        echo_dim = self.horizon + self.anom_len + self.yoy_len
        self.echo_enc = nn.Sequential(
            nn.Linear(echo_dim, d_model),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(d_model, d_model),
        )
        nn.init.normal_(self.echo_enc[-1].weight, 0.0, 0.02)
        nn.init.zeros_(self.echo_enc[-1].bias)

        head_d = min(int(cfg.get("head_d", 8)), d_model)
        self.head_proj = nn.Sequential(nn.Linear(d_model, head_d), nn.GELU())
        self.head_flat = nn.Sequential(nn.Dropout(fc_drop), nn.Linear(self.n_patches * head_d, self.horizon))
        self.head_echo = nn.Sequential(nn.Dropout(fc_drop), nn.Linear(d_model, self.horizon))
        nn.init.normal_(self.head_echo[-1].weight, 0.0, 0.02)
        nn.init.zeros_(self.head_echo[-1].bias)
        self.anom_ar = nn.Linear(self.anom_len, self.horizon, bias=False)
        nn.init.zeros_(self.anom_ar.weight)
        self.echo_gate_h = nn.Parameter(torch.linspace(0.0, 1.0, self.horizon).view(1, 1, self.horizon))

    def _run_head(self, z_rec, anchor, anom, yoy_anom, mu, std) -> torch.Tensor:
        B, C, L = z_rec.shape
        # Replicate-pad tail by stride, then deterministic unfold into patches
        pad = z_rec[..., -1:].expand(B, C, self.stride)
        zp = torch.cat((z_rec, pad), dim=-1)  # [B, C, L + stride]
        patches = zp.unfold(dimension=-1, size=self.patch_len, step=self.stride)  # [B, C, Np, p_len]
        h = self.stem(patches.float()) + self.pos_emb
        for blk in self.blocks:
            h = blk(h)
        h = self.out_norm(h)

        echo_feats = [anchor, anom]
        if yoy_anom is not None:
            echo_feats.append(yoy_anom)
        e_h = self.echo_enc(torch.cat(echo_feats, dim=-1).float())

        h_flat = self.head_proj(h).reshape(B, C, -1)
        y_tcn = self.head_flat(h_flat) + self.head_echo(h.mean(dim=2) + e_h)
        g_h = torch.sigmoid(self.echo_gate_h)
        y_z = g_h * anchor.float() + y_tcn + self.anom_ar(anom.float())
        return self.norm.denorm(y_z, mu, std).transpose(1, 2).contiguous()

    def forward_from_series(self, series: torch.Tensor, origins: torch.Tensor) -> torch.Tensor:
        return self._run_head(*self._extract_features_from_series(series, origins))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self._run_head(*self._extract_features_from_window(x))


SPARSE_ECHO_FAMILIES = {
    "SparseAnnualGraphFormerNet": SparseAnnualGraphFormerNet,
    "SparseAnnualStarV2Net": SparseAnnualStarV2Net,
    "RobustMedianRevINLinearNet": RobustMedianRevINLinearNet,
    "RobustMedianRevINStarNet": RobustMedianRevINStarNet,
    "HurdleMaskedSparseLagNet": HurdleMaskedSparseLagNet,
    "CausalFIREmpiricalBayesDriftNet": CausalFIREmpiricalBayesDriftNet,
    "RobustMedianRevINWrappedNet": RobustMedianRevINWrappedNet,
    "SparseEchoSpectralDUETNet": SparseEchoSpectralDUETNet,
    "MultiRateNHitsEchoNet": MultiRateNHitsEchoNet,
    "ModernTCNEchoNet": ModernTCNEchoNet,
}
