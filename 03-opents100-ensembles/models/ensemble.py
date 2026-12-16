"""Frozen 1-to-4 member simplex ensemble with heterogeneous per-member lookback slicing."""
from __future__ import annotations

import hashlib

import numpy as np
import torch
from torch import nn

from .ensemble_stacker import solve_reg_simplex
from .registry import build_model
from .tfb_runner import (
    OpenTSChampionModel, _batch, _loader, _locked_precision, _normalize, _scaler, _seeded,
)


class _MemberTrainer(OpenTSChampionModel):
    """Run the locked FP32 rolling-window training recipe for a single ensemble member."""

    @staticmethod
    def _training_prediction(model, inputs):
        prediction = model(inputs)
        aux = model.get_aux_loss() if hasattr(model, "get_aux_loss") else 0.0
        return prediction, (0.0 if aux is None else aux)


def _fit_member(entry: dict, values: torch.Tensor, train_end: int, val_end: int, seed: int) -> nn.Module:
    length = int(entry["seq_len"])
    horizon = int(entry["horizon"])
    batch = int(entry["batch_size"])
    patience = int(entry["patience"])
    with _seeded(values.device, seed):
        model = build_model(entry).float().to(values.device)
        if hasattr(model, "bind_train_stats"):
            model.bind_train_stats(values[:train_end])
        if getattr(model, "is_closed_form", False):
            return model.eval().cpu()
        windows = values.unfold(0, length + horizon, 1).transpose(1, 2)
        trainer = _MemberTrainer(
            seq_len=length, horizon=horizon, num_epochs=int(entry["max_epochs"]),
            patience=patience, batch_size=batch, aux_weight=float(entry.get("aux_weight", 0.0)),
            grad_clip=entry.get("grad_clip"), device=values.device, **entry["optimizer_recipe"],
        )
        train = _loader(length, train_end, horizon, batch, train=True)
        valid = _loader(train_end, val_end, horizon, batch)
        model, _, _ = trainer._fit_weights(model, windows, train, valid)
    return model.cpu()


@torch.no_grad()
def _validation_weights(models, seq_lens, values, train_end, val_end, horizon, batch,
                        reg_frac: float = 0.005, max_weight: float = 0.45):
    """Fit bounded regularized simplex weights on aligned validation residuals."""
    max_len = max(seq_lens)
    first, stop = max(train_end, max_len), val_end - horizon + 1
    windows = values.unfold(0, max_len + horizon, 1).transpose(1, 2)
    gram = values.new_zeros((len(models), len(models)), dtype=torch.float64)
    count = 0
    for start in range(first, stop, batch):
        origins = torch.arange(start, min(start + batch, stop), device=values.device)
        history, truth = _batch(windows, origins, max_len)
        truth = truth.double()
        errors = torch.stack([
            (model(history[:, -L:, :]).double() - truth).reshape(-1)
            for model, L in zip(models, seq_lens)
        ])
        gram.addmm_(errors, errors.T)
        count += truth.numel()
    return solve_reg_simplex(gram.cpu().numpy() / count, reg_frac=reg_frac, max_weight=max_weight)


class FrozenEnsemble(nn.Module):
    """Construct one flat final-state OpenTS-100 task ensemble (1 to 4 heterogeneous members).

    Inputs to ``forward(history)`` have shape ``[B, max_seq_len, C]`` in training-prefix
    standardized units; each member automatically slices its own trailing ``seq_len``.
    """

    def __init__(self, task: dict, seed: int, dataset_meta: dict | None = None):
        super().__init__()
        self.entries = task["members"]
        self.seed = int(seed)
        self.dataset = task["dataset"]
        self.horizon = int(task["horizon"])
        self.validation_data_sha256 = task.get("validation_data_sha256")
        if not 1 <= len(self.entries) <= 4:
            raise ValueError("A frozen final ensemble requires one to four members")
        self.seq_lens = [int(e["seq_len"]) for e in self.entries]
        self.max_seq_len = max(self.seq_lens)
        self.channels = int(self.entries[0]["channels"])
        self.train_end = int(dataset_meta["train_end"]) if dataset_meta else int(task.get("train_end", 0))
        self.val_end = int(dataset_meta["val_end"]) if dataset_meta else int(task.get("val_end", 0))
        for entry in self.entries:
            if int(entry["channels"]) != self.channels or int(entry["horizon"]) != self.horizon:
                raise ValueError("All ensemble members must share horizon and channel count")
        weights = np.asarray(task["weights_by_seed"][str(self.seed)], dtype=np.float64)
        if (weights.shape != (len(self.entries),) or not np.isfinite(weights).all()
                or np.any(weights < -1e-12) or abs(weights.sum() - 1.0) > 1e-6):
            raise ValueError("Expected nonnegative simplex weights summing to 1")
        weights = np.clip(weights, 0.0, None)
        weights = weights / weights.sum()
        self.members = nn.ModuleList(build_model(entry).float() for entry in self.entries)
        self.register_buffer("weights", torch.from_numpy(weights))
        self.register_buffer("mean", torch.zeros(self.channels, dtype=torch.float64))
        self.register_buffer("scale", torch.ones_like(self.mean))
        self.register_buffer("scaler_fitted", torch.tensor(False))
        self.eval()

    def forward(self, history: torch.Tensor) -> torch.Tensor:
        """Combine FP32 member forecasts in frozen member order. Output shape: [B, H, C]."""
        if history.ndim != 3 or history.shape[2] != self.channels or history.shape[1] < self.max_seq_len:
            raise ValueError(f"Expected [batch, >= {self.max_seq_len}, {self.channels}]")
        with torch.amp.autocast(device_type=history.device.type, enabled=False):
            history = history.float()
            prediction = history.new_zeros((len(history), self.horizon, self.channels))
            for weight, model, seq_len in zip(self.weights, self.members, self.seq_lens):
                prediction = prediction + model(history[:, -seq_len:, :]) * weight
        return prediction

    def forecast_fit(self, raw_prefix, *, device=None, reg_frac: float = 0.0, max_weight: float = 1.0):
        """Train on raw rows [:train_end] and refit simplex weights on [train_end:val_end]."""
        raw = np.ascontiguousarray(raw_prefix, dtype="<f8")
        if raw.shape != (self.val_end, self.channels):
            raise ValueError("Expected exactly the numeric train + validation prefix in chronological order")
        if self.validation_data_sha256 is not None:
            digest = hashlib.sha256(memoryview(raw).cast("B")).hexdigest()
            if digest != self.validation_data_sha256:
                raise ValueError("Train + validation prefix SHA-256 differs from the frozen registry")
        device = torch.device(device or self.weights.device)
        if device.type not in ("cpu", "cuda"):
            raise ValueError("FP32 training with FP64 residual accumulation requires CPU or CUDA")
        mean, scale = _scaler(raw[:self.train_end])
        with _locked_precision(device):
            values = _normalize(raw, mean, scale).to(device)
            members = nn.ModuleList(
                _fit_member(entry, values, self.train_end, self.val_end, self.seed)
                for entry in self.entries
            )
            members.to(device).eval()
            batch = min(max(1, (4 * 1024**2) // (self.channels * self.horizon)),
                        *(int(entry["batch_size"]) for entry in self.entries))
            weights = _validation_weights(
                members, self.seq_lens, values, self.train_end, self.val_end,
                self.horizon, batch, reg_frac=reg_frac, max_weight=max_weight,
            )
        self.members = members
        self.weights = torch.from_numpy(weights).to(device)
        self.mean = torch.from_numpy(mean).to(device)
        self.scale = torch.from_numpy(scale).to(device)
        self.scaler_fitted = torch.tensor(True, device=device)
        return self.eval()

    @torch.no_grad()
    def forecast(self, raw_history):
        """Return a raw-unit [H, C] or [B, H, C] NumPy forecast after forecast_fit."""
        if not self.scaler_fitted.item():
            raise RuntimeError("Call forecast_fit or restore a fitted ensemble state_dict first")
        raw = np.asarray(raw_history, dtype=np.float64)
        single = raw.ndim == 2
        if single:
            raw = raw[None]
        mean = self.mean.cpu().numpy()
        scale = self.scale.cpu().numpy()
        device = self.weights.device
        with _locked_precision(device):
            normalized = _normalize(raw[:, -self.max_seq_len:, :], mean, scale).to(device)
            result = self(normalized).cpu().numpy() * scale + mean
        return result[0] if single else result
