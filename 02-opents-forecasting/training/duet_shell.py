"""DUET outer model shell shared by all tasks.

Uses the unmodified official DUET model and ``forecast_fit`` statements from the
pinned DUET repository. The fit function is instrumented in memory, with checked
source anchors, to write exact epoch-boundary checkpoints; the third-party
checkout itself is never patched.
"""
from __future__ import annotations

import hashlib
import inspect
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import textwrap
import time
import types

import numpy as np

# The pinned upstream EarlyStopping uses the removed NumPy alias np.Inf.
if not hasattr(np, "Inf"):
    np.Inf = np.inf

import pandas as pd
import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = Path(os.environ.get("DUET_UPSTREAM", REPO_ROOT / "third_party" / "DUET"))
if not (UPSTREAM / "ts_benchmark/baselines/duet/duet.py").is_file():
    raise RuntimeError(f"Official DUET checkout missing at {UPSTREAM}; run scripts/setup_third_party.sh")
sys.path.insert(0, str(UPSTREAM))
# Upstream baselines.utils imports just timefeatures, but the enclosing package
# eagerly imports every unrelated forecasting model. Load the official leaf
# module without that unrelated, dependency-heavy initializer.
_ts_lib_name = "ts_benchmark.baselines.time_series_library"
_ts_lib = types.ModuleType(_ts_lib_name)
_ts_lib.__path__ = [str(UPSTREAM / "ts_benchmark/baselines/time_series_library")]
sys.modules[_ts_lib_name] = _ts_lib

from ts_benchmark.baselines import deep_forecasting_model_base as upstream_base
from ts_benchmark.baselines.duet.duet import DUET
from ts_benchmark.baselines.duet.layers.Autoformer_EncDec import series_decomp
from ts_benchmark.utils.random_utils import fix_all_random_seed

COMMIT = "dcc6e6780a9138731b64b9b5398a94a1d97033f0"
ETT_CHANNELS = ["HUFL", "HULL", "MUFL", "MULL", "LUFL", "LULL", "OT"]


def emit(event, **kw):
    print(json.dumps({"event": event, **kw}, default=str), flush=True)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def atom_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, prefix=".json-", delete=False) as f:
        json.dump(obj, f, indent=2, allow_nan=False)
        f.write("\n")
        tmp = f.name
    os.replace(tmp, path)


def atom_torch(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".ckpt-", suffix=".pt", delete=False) as f:
        tmp = Path(f.name)
    try:
        torch.save(obj, tmp)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def rng_state():
    return {"python": random.getstate(), "numpy": np.random.get_state(),
            "torch_cpu": torch.get_rng_state(), "torch_cuda": torch.cuda.get_rng_state_all()}


def restore_rng(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch_cpu"].cpu())
    torch.cuda.set_rng_state_all([t.cpu() for t in state["torch_cuda"]])


def check_upstream():
    commit = subprocess.check_output(["git", "-C", str(UPSTREAM), "rev-parse", "HEAD"], text=True).strip()
    if commit != COMMIT:
        raise RuntimeError(f"DUET source revision differs: {commit} (expected {COMMIT})")
    dirty = subprocess.check_output(["git", "-C", str(UPSTREAM), "status", "--porcelain",
                                     "--untracked-files=no"], text=True).strip()
    if dirty:
        raise RuntimeError("Official DUET checkout is modified")


class ShellDUET(DUET):
    """Official DUET with resumable epoch checkpoints; subclasses replace the experts."""

    def __init__(self, *, output_dir, identity, resume=False, stop_after=None, **params):
        super().__init__(**params)
        self.output_dir = Path(output_dir)
        self.identity = identity
        self.resume_requested = resume
        self.stop_after = stop_after
        self.stop_requested = False
        self.paused = False
        self.epoch = 0
        self.best_epoch = None
        self.global_step = 0
        self.history = []
        self.restored = []

    def _resume_prepare(self, optimizer):
        self.optimizer = optimizer
        path = self.output_dir / "last_checkpoint.pt"
        if not self.resume_requested:
            if path.exists():
                raise FileExistsError(f"Explicit --resume required for {path}")
            return 0
        if not path.exists():
            raise FileNotFoundError(path)
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        if ckpt["format"] != 1 or ckpt["identity"] != self.identity:
            raise ValueError("Checkpoint identity mismatch")
        if ckpt["resolved_config"] != vars(self.config):
            raise ValueError("Resolved DUET config mismatch")
        self.model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        self.check_point = ckpt["best_model"]
        self.scaler = ckpt["standard_scaler"]
        self.early_stopping.__dict__.update(ckpt["early_stopping"])
        self.history = ckpt["history"]
        self.epoch = ckpt["epoch"]
        self.global_step = ckpt["global_step"]
        self.best_epoch = ckpt["best_epoch"]
        restore_rng(ckpt["rng"])
        self.restored = ["model", "optimizer", "best_model", "early_stopping", "standard_scaler",
                         "epoch", "global_step", "history", "python_rng", "numpy_rng",
                         "torch_cpu_rng", "all_cuda_rng", "stateless_epoch_lr"]
        atom_json(self.output_dir / "resume_receipt.json", {"at_epoch": self.epoch,
                  "restored": self.restored})
        emit("resumed", epoch=self.epoch, restored=self.restored)
        return self.config.num_epochs if self.early_stopping.early_stop else self.epoch

    def _epoch_begin(self, number):
        self.epoch = number
        self.epoch_start = time.monotonic()
        self.batch_losses = []
        self.epoch_lr = self.optimizer.param_groups[0]["lr"]

    def _batch_end(self, total_loss):
        self.global_step += 1
        self.batch_losses.append(float(total_loss.detach()))

    def _epoch_end(self, valid_loss, improved, stopped):
        if improved:
            self.best_epoch = self.epoch
        row = {"epoch": self.epoch, "global_step": self.global_step,
               "train_total_loss": float(np.mean(self.batch_losses)),
               "validation_mae": float(valid_loss), "lr": self.epoch_lr,
               "next_lr": self.optimizer.param_groups[0]["lr"],
               "best_epoch": self.best_epoch,
               "best_validation_mae": float(self.early_stopping.val_loss_min),
               "early_stop_counter": self.early_stopping.counter,
               "early_stopped": bool(stopped), "epoch_seconds": time.monotonic() - self.epoch_start}
        if not np.isfinite(row["validation_mae"]) or not np.isfinite(row["train_total_loss"]):
            raise FloatingPointError("Non-finite loss")
        self.history.append(row)
        atom_torch(self.output_dir / "last_checkpoint.pt", {
            "format": 1, "identity": self.identity, "resolved_config": vars(self.config),
            "model": self.model.state_dict(), "optimizer": self.optimizer.state_dict(),
            "best_model": self.check_point, "standard_scaler": self.scaler,
            "early_stopping": vars(self.early_stopping), "epoch": self.epoch,
            "global_step": self.global_step, "best_epoch": self.best_epoch,
            "history": self.history, "rng": rng_state()})
        atom_json(self.output_dir / "history.json", self.history)
        self.paused = not stopped and self.epoch < self.config.num_epochs and (
            self.stop_requested or self.stop_after is not None and self.epoch >= self.stop_after)
        atom_json(self.output_dir / "status.json", {"status": "paused" if self.paused else "training", **row})
        emit("epoch", **row)


def instrument_fit():
    source = textwrap.dedent(inspect.getsource(upstream_base.DeepForecastingModelBase.forecast_fit))
    replacements = [
        ("for epoch in range(config.num_epochs):",
         "start_epoch = self._resume_prepare(optimizer)\n    for epoch in range(start_epoch, config.num_epochs):\n        self._epoch_begin(epoch + 1)"),
        ('            if self.config.lradj == "TST":',
         '            self._batch_end(total_loss)\n\n            if self.config.lradj == "TST":'),
        ("            if self.early_stopping.early_stop:\n                break",
         "            if self.early_stopping.early_stop:\n                self._epoch_end(valid_loss, improved, True)\n                break"),
        ('        if self.config.lradj != "TST":\n            self._adjust_lr(optimizer, epoch + 1, config)',
         '        if self.config.lradj != "TST":\n            self._adjust_lr(optimizer, epoch + 1, config)\n        self._epoch_end(valid_loss, improved, False)\n        if self.paused:\n            break'),
    ]
    for old, new in replacements:
        if source.count(old) != 1:
            raise RuntimeError(f"Pinned official fit implementation changed: {old}")
        source = source.replace(old, new)
    scope = dict(vars(upstream_base))
    exec(compile(source, "<official-duet-fit-with-checkpoints>", "exec"), scope)
    ShellDUET.forecast_fit = scope["forecast_fit"]
    return source


INSTRUMENTED_SOURCE = instrument_fit()
