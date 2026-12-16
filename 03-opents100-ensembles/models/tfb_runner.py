"""TFB ModelBase wrapper using the locked OpenTS FP32 rolling-window training recipe."""

from contextlib import contextmanager
import math
import os

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

try:
    from ts_benchmark.models.model_base import ModelBase
except ModuleNotFoundError as exc:
    if exc.name != "ts_benchmark":
        raise
    ModelBase = object  # Standalone offline execution requires only NumPy and PyTorch.

from .model import Model, _dimension


@contextmanager
def _locked_precision(device):
    """Enforce deterministic pure-FP32 execution, restoring process settings on exit."""
    if os.environ.get("TORCH_ALLOW_TF32_CUBLAS_OVERRIDE") == "1":
        raise ValueError("FP32 requires TORCH_ALLOW_TF32_CUBLAS_OVERRIDE to be unset or 0")
    if device.type == "cuda":
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    precision = torch.get_float32_matmul_precision()
    deterministic = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    dtype, threads = torch.get_default_dtype(), torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        torch.set_default_dtype(torch.float32)
        torch.set_float32_matmul_precision("highest")
        torch.use_deterministic_algorithms(True)
        with torch.backends.cudnn.flags(enabled=True, benchmark=False, deterministic=True, allow_tf32=False):
            with torch.amp.autocast(device_type=device.type, enabled=False):
                yield
    finally:
        torch.use_deterministic_algorithms(deterministic, warn_only=warn_only)
        torch.set_float32_matmul_precision(precision)
        torch.set_default_dtype(dtype)
        torch.set_num_threads(threads)


def _scaler(train):
    mean, scale = train.mean(axis=0), train.std(axis=0)
    constant = np.all(train == train[0], axis=0)
    mean = np.where(constant, train[0], mean)
    scale = np.where(constant | (scale == 0), 1.0, scale)
    return mean, scale


@contextmanager
def _seeded(device, seed):
    devices = [device] if device.type == "cuda" else []
    with torch.random.fork_rng(devices=devices):
        torch.random.default_generator.manual_seed(seed)
        if device.type == "cuda":
            with torch.cuda.device(device):
                torch.cuda.manual_seed(seed)
        yield


def _normalize(values, mean, scale):
    normalized = ((values - mean) / scale).astype(np.float32)
    if not np.isfinite(normalized).all():
        raise FloatingPointError("Nonfinite standardized input")
    return torch.from_numpy(normalized)


def _loader(first, end, horizon, batch, train=False):
    if first > end - horizon:
        raise ValueError("Split contains no complete forecast window")
    loader = DataLoader(range(first, end - horizon + 1), batch_size=batch,
                        shuffle=True, drop_last=train, num_workers=0)
    if len(loader) == 0:
        raise ValueError("Training split contains fewer windows than batch_size")
    return loader


def _batch(windows, origins, length):
    block = windows[origins.to(windows.device) - length]
    return block[:, :length], block[:, length:]


@torch.no_grad()
def _validate(model, windows, loader, length):
    model.eval()
    mse, mae = [], []
    for origins in loader:
        history, target = _batch(windows, origins, length)
        prediction = model(history)
        mse.append(F.mse_loss(prediction, target))
        mae.append(F.l1_loss(prediction, target))
    return {key: float(torch.stack(values).cpu().numpy().mean())
            for key, values in (("val_mse", mse), ("val_mae", mae))}


class OpenTSChampionModel(ModelBase):
    """Train on TFB's training prefix and predict in original series units."""

    def __init__(self, *, family="OrthoDualTowerV21Baseline", architecture_config=None,
                 seq_len=None, horizon=None, pred_len=None, enc_in=None, norm=True,
                 use_amp=0, seed=None, optimizer="adamw", lr=3e-4, loss="mae",
                 lradj="cos20", batch_size=32, num_epochs=25, patience=5,
                 aux_weight=1.0, grad_clip=None, weight_decay=None,
                 protocol_train_end=None, protocol_val_end=None, device=None):
        self.family = family
        self.architecture_config = dict(architecture_config or {})
        self.seq_len = _dimension("seq_len", seq_len, self.architecture_config.get("seq_len"))
        self.horizon = _dimension("horizon", horizon, pred_len, self.architecture_config.get("pred_len"))
        specified_channels = self.architecture_config.get("enc_in")
        self.enc_in = (_dimension("enc_in", enc_in, specified_channels)
                       if enc_in is not None or specified_channels is not None else None)
        if not norm or use_amp:
            raise ValueError("The locked recipe requires norm=true and use_amp=0")
        self.batch_size = _dimension("batch_size", batch_size)
        self.num_epochs = _dimension("num_epochs", num_epochs)
        self.patience = _dimension("patience", patience)
        self.optimizer, self.loss, self.lradj = optimizer.lower(), loss.lower(), lradj.lower()
        if self.optimizer not in ("adam", "adamw") or self.loss not in ("mae", "mse", "huber"):
            raise ValueError("Unsupported optimizer or loss")
        if self.lradj not in ("type1", "type3", "cos20", "plateau"):
            raise ValueError(f"Unsupported learning-rate schedule {lradj!r}")
        self.lr = lr
        self.weight_decay = (1e-4 if self.optimizer == "adamw" else 0.0) if weight_decay is None else weight_decay
        self.aux_weight, self.grad_clip = aux_weight, grad_clip
        self.protocol_train_end, self.protocol_val_end = protocol_train_end, protocol_val_end
        self.seed = seed
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        if self.device.type not in ("cuda", "cpu"):
            raise ValueError("The locked recipe supports CUDA and CPU")
        self.model = None

    @property
    def model_name(self):
        return "OpenTSChampionModel"

    @staticmethod
    def required_hyper_params():
        return {"seq_len": "input_chunk_length", "horizon": "output_chunk_length", "norm": "norm"}

    def _step_schedule(self, optimizer, plateau, epoch, score):
        if self.lradj == "plateau":
            plateau.step(score)
            return
        if self.lradj == "type1":
            factor = 0.5 ** (epoch - 1)
        elif self.lradj == "type3":
            factor = 0.9 ** max(0, epoch + 1 - 3)
        else:
            factor = 0.5 * (1 + math.cos(math.pi * min(epoch, 20) / 20))
        for group in optimizer.param_groups:
            group["lr"] = self.lr * factor

    def _fit_weights(self, model, windows, train, valid):
        optimizer_type = torch.optim.AdamW if self.optimizer == "adamw" else torch.optim.Adam
        parameters = [p for p in model.parameters() if p.requires_grad]
        optimizer = optimizer_type(parameters, lr=self.lr, weight_decay=self.weight_decay)
        plateau = (torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.5, patience=2)
                   if self.lradj == "plateau" else None)
        criterion = {"mae": nn.L1Loss, "mse": nn.MSELoss, "huber": lambda: nn.HuberLoss(delta=0.5)}[self.loss]()
        stop_metric = "val_mse" if self.loss == "mse" else "val_mae"
        history, best_state, best_epoch = [], None, None
        best_score, misses = math.inf, 0
        for epoch in range(1, self.num_epochs + 1):
            model.train()
            total = torch.zeros((), dtype=torch.float64, device=self.device)
            for origins in train:
                optimizer.zero_grad(set_to_none=True)
                inputs, target = _batch(windows, origins, self.seq_len)
                prediction, auxiliary = self._training_prediction(model, inputs)
                loss = criterion(prediction, target) + self.aux_weight * auxiliary
                loss.backward()
                if self.grad_clip is not None:
                    nn.utils.clip_grad_norm_(parameters, self.grad_clip)
                optimizer.step()
                total += loss.detach()
            record = dict(epoch=epoch, train_loss=float(total / len(train)),
                          lr=optimizer.param_groups[0]["lr"], train_updates=len(train))
            if not math.isfinite(record["train_loss"]):
                raise FloatingPointError("Nonfinite training loss")
            history.append(record)
            if valid is None:
                best_epoch = epoch
                self._step_schedule(optimizer, plateau, epoch, record["train_loss"])
                continue
            record.update(_validate(model, windows, valid, self.seq_len))
            score = record[stop_metric]
            if not all(math.isfinite(record[k]) for k in ("val_mae", "val_mse")):
                raise FloatingPointError("Nonfinite validation loss")
            if score <= best_score:
                best_score, best_epoch, misses = score, epoch, 0
                best_state = {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}
            else:
                misses += 1
            if misses >= self.patience:
                break
            self._step_schedule(optimizer, plateau, epoch, score)
        if best_state is not None:
            model.load_state_dict(best_state)
        return model.eval(), history, best_epoch

    @staticmethod
    def _training_prediction(model, inputs):
        return model(inputs, return_aux=True)

    def forecast_fit(self, train_valid_data, *, covariates=None, train_ratio_in_tv=1.0, **kwargs):
        raw = np.ascontiguousarray(train_valid_data, dtype=np.float64)
        if raw.ndim != 2 or not 0 < train_ratio_in_tv <= 1:
            raise ValueError("Expected [time, channels] data and a train_ratio_in_tv in (0, 1]")
        val_end, channels = raw.shape
        train_end = int(val_end * train_ratio_in_tv)
        if self.protocol_val_end is not None and self.protocol_val_end != val_end:
            raise ValueError(f"Expected validation boundary {self.protocol_val_end}, got {val_end}")
        if self.protocol_train_end is not None and self.protocol_train_end != train_end:
            raise ValueError(f"Expected training boundary {self.protocol_train_end}, got {train_end}")
        _dimension("enc_in", self.enc_in, channels)
        train = _loader(self.seq_len, train_end, self.horizon, self.batch_size, train=True)
        valid = (_loader(train_end, val_end, self.horizon, self.batch_size)
                 if train_end != val_end else None)
        mean, scale = _scaler(raw[:train_end])
        seed = torch.initial_seed() if self.seed is None else self.seed
        with _locked_precision(self.device), _seeded(self.device, seed):
            model = Model(family=self.family, architecture_config=self.architecture_config,
                          seq_len=self.seq_len, horizon=self.horizon, enc_in=channels).to(self.device)
            values = _normalize(raw, mean, scale).to(self.device)
            windows = values.unfold(0, self.seq_len + self.horizon, 1).transpose(1, 2)
            model, history, best_epoch = self._fit_weights(model, windows, train, valid)
        self.model, self.mean_, self.scale_ = model, mean, scale
        self.history_, self.best_epoch_ = history, best_epoch
        return self

    def _predict(self, horizon, batch):
        if self.model is None:
            raise RuntimeError("Call forecast_fit before forecasting")
        if horizon != self.horizon:
            raise ValueError(f"Model trained for horizon {self.horizon}, got {horizon}")
        raw = np.asarray(batch, dtype=np.float64)
        if raw.ndim != 3 or raw.shape[1:] != (self.seq_len, len(self.mean_)):
            raise ValueError("Expected [batch, seq_len, fitted_channels] forecast history")
        with torch.no_grad(), _locked_precision(self.device):
            pred = self.model(_normalize(raw, self.mean_, self.scale_).to(self.device)).cpu().numpy()
        return pred * self.scale_ + self.mean_

    def forecast(self, horizon, series, *, covariates=None):
        return self._predict(horizon, np.asarray(series)[None, -self.seq_len:])[0]

    def batch_forecast(self, horizon, batch_maker, **kwargs):
        batch = batch_maker.make_batch(self.batch_size, self.seq_len)
        return self._predict(horizon, batch["input"])
