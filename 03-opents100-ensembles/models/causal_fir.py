"""Exact algebraic causal FIR DAG projection and martingale/wrapped forecasters."""
from __future__ import annotations

import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def fit_causal_fir_graph(
    z_train: np.ndarray,
    max_w: int = 32,
    rel_tol: float = 0.02,
    ridge: float = 1e-8,
) -> tuple[list[int], list[tuple[int, int, np.ndarray, float]]]:
    """Discover verified exact causal single-source FIR identities strictly inside train[:T].

    Returns:
      roots: sorted list of root channel indices (not derived).
      edges: topologically ordered list of `(child, parent, w[max_w], bias)` where
             `z[t, child] ~= bias + sum_{k=0..max_w-1} w[k] * z[t-k, parent]`.
    """
    T, C = z_train.shape
    if C < 2 or C > 64 or T < max(max_w + 40, 100):
        return list(range(C)), []
    W = int(max_w)
    split = int(0.7 * T)
    if split - W < W + 5 or T - split < 15:
        return list(range(C)), []

    cand_edges: list[tuple[float, int, int]] = []
    # Precompute lagged design matrices for fit and holdout splits
    X1_all = []
    X2_all = []
    ones1 = np.ones((split - W, 1), dtype=np.float64)
    ones2 = np.ones((T - split, 1), dtype=np.float64)
    for j in range(C):
        X1 = np.concatenate([np.stack([z_train[W - k:split - k, j] for k in range(W)], 1), ones1], 1)
        X2 = np.concatenate([np.stack([z_train[split - k:T - k, j] for k in range(W)], 1), ones2], 1)
        X1_all.append(X1)
        X2_all.append(X2)

    reg = ridge * np.eye(W + 1, dtype=np.float64)
    reg[-1, -1] = 0.0
    for c in range(C):
        y1 = z_train[W:split, c]
        y2 = z_train[split:T, c]
        sdiff = float(np.diff(y2).std()) + 1e-12
        best_rel, best_j = 1e9, -1
        for j in range(C):
            if j == c:
                continue
            X1 = X1_all[j]
            try:
                coef = np.linalg.solve(X1.T @ X1 + reg, X1.T @ y1)
            except np.linalg.LinAlgError:
                continue
            rmse = float(np.mean((y2 - X2_all[j] @ coef) ** 2) ** 0.5)
            rel = rmse / sdiff
            if rel < best_rel:
                best_rel, best_j = rel, j
        if best_rel < rel_tol and best_j >= 0:
            cand_edges.append((best_rel, c, best_j))

    # Build strictly acyclic forest (pick tightest edges first, avoid cycles)
    cand_edges.sort(key=lambda t: t[0])
    parent_of: dict[int, int] = {}

    def _reaches(start: int, target: int) -> bool:
        cur = start
        seen = set()
        while cur in parent_of and cur not in seen:
            seen.add(cur)
            cur = parent_of[cur]
            if cur == target:
                return True
        return False

    for _, c, j in cand_edges:
        if c not in parent_of and not _reaches(j, c):
            parent_of[c] = j

    # Topological order (parents before children) and refit on full z_train[:T]
    order: list[int] = []
    placed = {c for c in range(C) if c not in parent_of}
    while len(placed) < C:
        progressed = False
        for c, j in list(parent_of.items()):
            if c not in placed and j in placed:
                order.append(c)
                placed.add(c)
                progressed = True
        if not progressed:
            break

    edges: list[tuple[int, int, np.ndarray, float]] = []
    ones_f = np.ones((T - W, 1), dtype=np.float64)
    for c in order:
        j = parent_of[c]
        Xf = np.concatenate([np.stack([z_train[W - k:T - k, j] for k in range(W)], 1), ones_f], 1)
        yf = z_train[W:T, c]
        coef = np.linalg.solve(Xf.T @ Xf + reg, Xf.T @ yf)
        w = coef[:W].astype(np.float64)
        b = float(coef[W])
        edges.append((c, j, w, b))

    roots = sorted(c for c in range(C) if c not in parent_of)
    return roots, edges


class CausalFIRProjector(nn.Module):
    """Differentiable exact causal FIR rollout layer for verified derived channels."""

    def __init__(self, L: int, H: int, C: int, max_w: int = 32, rel_tol: float = 0.02):
        super().__init__()
        self.L = int(L)
        self.H = int(H)
        self.C = int(C)
        self.W = int(min(max_w, L))
        self.rel_tol = float(rel_tol)
        self.roots: list[int] = list(range(C))
        self.edge_meta: list[tuple[int, int]] = []
        # Buffers populated via bind_train_stats(z_train)
        self.register_buffer("edge_w", torch.zeros(0, self.W))
        self.register_buffer("edge_b", torch.zeros(0))
        self.register_buffer("train_drift", torch.zeros(C))
        self.register_buffer("train_std_diff", torch.ones(C))
        self.has_fir = False

    def bind_train_stats(self, z_train_t: torch.Tensor) -> None:
        z_np = z_train_t.detach().cpu().numpy().astype(np.float64)
        drift = np.diff(z_np, axis=0).mean(axis=0) if len(z_np) > 1 else np.zeros(self.C)
        sdiff = np.diff(z_np, axis=0).std(axis=0) + 1e-6 if len(z_np) > 1 else np.ones(self.C)
        dev = self.train_drift.device
        self.train_drift = torch.tensor(drift, dtype=torch.float32, device=dev)
        self.train_std_diff = torch.tensor(sdiff, dtype=torch.float32, device=dev)

        roots, edges = fit_causal_fir_graph(z_np, max_w=self.W, rel_tol=self.rel_tol)
        self.roots = roots
        self.edge_meta = [(c, j) for c, j, _, _ in edges]
        if edges:
            ws = np.stack([w for _, _, w, _ in edges], axis=0)
            bs = np.array([b for _, _, _, b in edges], dtype=np.float64)
            self.edge_w = torch.tensor(ws, dtype=torch.float32, device=dev)
            self.edge_b = torch.tensor(bs, dtype=torch.float32, device=dev)
            self.has_fir = True
        else:
            self.edge_w = torch.zeros(0, self.W, dtype=torch.float32, device=dev)
            self.edge_b = torch.zeros(0, dtype=torch.float32, device=dev)
            self.has_fir = False

    def project(self, x: torch.Tensor, y_pred: torch.Tensor) -> torch.Tensor:
        """Apply verified causal FIR identities in topological order.
        x: [B, L, C], y_pred: [B, H, C] -> [B, H, C] (differentiable wrt root preds!).
        """
        if not self.has_fir:
            return y_pred
        W, H = self.W, self.H
        # Maintain channel tensors as list to avoid in-place autograd issues
        cols = [y_pred[:, :, c] for c in range(self.C)]
        hist = x[:, -W:, :]  # [B, W, C]
        for e_idx, (c, j) in enumerate(self.edge_meta):
            seq = torch.cat([hist[:, :, j], cols[j]], dim=1)  # [B, W + H]
            w = self.edge_w[e_idx]  # [W], k=0 is current step t
            b = self.edge_b[e_idx]
            # Exact causal FIR via contiguous slice accumulation (zero conv1d nondeterminism!)
            out_c = seq.new_full((x.shape[0], H), float(b.item()))
            for k in range(W):
                wk = w[k]
                if wk.abs().item() > 1e-10:
                    start = W - k
                    out_c = out_c + wk * seq[:, start:start + H]
            cols[c] = out_c
        return torch.stack(cols, dim=2)


class CausalFIRMartingaleNet(nn.Module):
    """Zero-overfit closed-form Martingale / Damped-Drift / EMA-Anchor + exact CausalFIR rollout."""
    is_closed_form = True

    def __init__(self, seq_len: int, horizon: int, channels: int, cfg: dict):
        super().__init__()
        self.L = int(seq_len)
        self.H = int(horizon)
        self.C = int(channels)
        self.alpha = float(cfg.get("drift_alpha", 0.0))
        self.tau = float(cfg.get("drift_tau", 0.0))  # 0 => linear h; >0 => tau*(1 - exp(-h/tau))
        self.ema_k = int(cfg.get("ema_k", 1))        # 1 => exact x[-1]
        self.use_fir = bool(cfg.get("use_fir", True))
        self.rel_tol = float(cfg.get("rel_tol", 0.02))
        self.fir = CausalFIRProjector(self.L, self.H, self.C, max_w=min(32, self.L), rel_tol=self.rel_tol)
        self.register_buffer("steps", torch.arange(1, self.H + 1, dtype=torch.float32).view(1, self.H, 1))
        self.dummy = nn.Parameter(torch.zeros(1), requires_grad=False)

    def fit_closed_form(self, z_train: torch.Tensor) -> None:
        self.fir.bind_train_stats(z_train)
        if not self.use_fir:
            self.fir.has_fir = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.ema_k <= 1:
            anc = x[:, -1:, :]
        else:
            k = min(self.ema_k, x.shape[1])
            anc = x[:, -k:, :].mean(dim=1, keepdim=True)
        if self.tau > 0.0:
            sh = self.tau * (-torch.expm1(-self.steps / self.tau))
        else:
            sh = self.steps
        y = anc + (self.alpha * sh) * self.fir.train_drift.view(1, 1, self.C)
        return self.fir.project(x, y)


class CausalFIRWrappedNet(nn.Module):
    """Wraps ANY multivariate neural backbone inside exact differentiable CausalFIRProjector
    so training gradients backpropagate all-channel loss through exact causal algebraic identities."""
    is_closed_form = False

    def __init__(self, seq_len: int, horizon: int, channels: int, cfg: dict):
        super().__init__()
        self.L = int(seq_len)
        self.H = int(horizon)
        self.C = int(channels)
        inner_fam = cfg["inner_family"]
        inner_cfg = dict(cfg["inner_config"])
        self.fir = CausalFIRProjector(self.L, self.H, self.C, max_w=min(32, self.L), rel_tol=float(cfg.get("rel_tol", 0.02)))
        from .registry import build_backbone
        self.inner = build_backbone(inner_fam, self.L, self.H, self.C, inner_cfg)

    def bind_train_stats(self, z_train: torch.Tensor) -> None:
        self.fir.bind_train_stats(z_train)

    def get_aux_loss(self):
        return self.inner.get_aux_loss() if hasattr(self.inner, "get_aux_loss") else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.inner(x)
        return self.fir.project(x, y)


CAUSAL_FIR_FAMILIES = {
    "CausalFIRMartingaleNet": CausalFIRMartingaleNet,
    "CausalFIRWrappedNet": CausalFIRWrappedNet,
}
