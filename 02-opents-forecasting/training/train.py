"""Training and rolling evaluation shared by all tasks."""
from __future__ import annotations

import fcntl
import json
from pathlib import Path
import signal
import time

import numpy as np
import torch

from . import duet_shell as base


def make_model_class(build_experts):
    class ReleasedDUET(base.ShellDUET):
        """Official two-expert Top-1 DUET; only the two routed expert networks are replaced."""

        def _init_model(self):
            model = base.DUET._init_model(self)
            if (model.cluster.num_experts != 2 or model.cluster.k != 1
                    or model.cluster.CI != 1 or not model.cluster.noisy_gating):
                raise RuntimeError("Requires the two-expert Top-1 DUET shell")
            model.cluster.experts = build_experts(self.config.moving_avg, base.series_decomp)
            return model

    return ReleasedDUET


def evaluate_range(model, series, start, end, *, seed, channels):
    """Stride-one rolling forecast over [start, end) with the official batch_forecast."""
    base.fix_all_random_seed(seed)
    horizon = model.config.horizon
    origins = list(range(start, end - horizon + 1))
    module = __import__("ts_benchmark.evaluation.strategy.rolling_forecast",
                        fromlist=["RollingForecastEvalBatchMaker", "RollingForecastPredictBatchMaker"])
    maker = module.RollingForecastEvalBatchMaker(series, origins, {"exog": None})
    predictor = module.RollingForecastPredictBatchMaker(maker)
    count, squared, absolute = 0, 0.0, 0.0
    channel_sq = np.zeros(channels, dtype=np.float64)
    started = time.monotonic()
    while predictor.has_more_batches():
        prediction = model.batch_forecast(horizon, predictor)
        target = np.stack([series.iloc[i:i + horizon].values
                           for i in origins[count:count + len(prediction)]])
        pred_norm = model.scaler.transform(prediction.reshape(-1, channels)).reshape(prediction.shape)
        target_norm = model.scaler.transform(target.reshape(-1, channels)).reshape(target.shape)
        delta = pred_norm - target_norm
        squared += float(np.square(delta).sum())
        absolute += float(np.abs(delta).sum())
        channel_sq += np.square(delta).sum(axis=(0, 1))
        count += len(prediction)
    if count != len(origins):
        raise RuntimeError(f"Forecast origins incomplete: {count}/{len(origins)}")
    denominator = count * horizon * channels
    return {"mse": squared / denominator, "mae": absolute / denominator,
            "origins": count, "seconds": time.monotonic() - started}


def run(*, task, model_class, params, series, split, out: Path, seed, resume, stop_after):
    """Train with official DUET validation-MAE early stopping, then evaluate."""
    channels = series.shape[1]
    identity = {"task": task, "seed": seed, "params": params,
                "split": split, "duet_commit": base.COMMIT}
    out.mkdir(parents=True, exist_ok=True)
    with (out / "run.lock").open("w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f"Another process is using {out}") from error
        if (out / "results.json").exists():
            raise FileExistsError(f"Completed run already exists: {out}")
        ident_path = out / "run_config.json"
        if ident_path.exists() and json.loads(ident_path.read_text()) != identity:
            raise ValueError(f"Run configuration differs from existing output: {out}")
        base.atom_json(ident_path, identity)
        base.fix_all_random_seed(seed)
        model = model_class(output_dir=out, identity=identity,
                            resume=resume, stop_after=stop_after, **params)

        def request_stop(signum, frame):
            model.stop_requested = True
            base.emit("stop_requested", signum=signum, boundary="next epoch")

        signal.signal(signal.SIGTERM, request_stop)
        signal.signal(signal.SIGINT, request_stop)
        started = time.monotonic()
        base.emit("train_start", task=task, seed=seed, params=params)
        model.forecast_fit(series.iloc[:split["tv_end"]], train_ratio_in_tv=split["train_ratio_in_tv"])
        if model.paused:
            base.emit("paused", epoch=model.epoch)
            return None
        if model.check_point is None or model.best_epoch is None:
            raise RuntimeError("No early-stopping checkpoint")
        base.atom_torch(out / "best_model.pt", {"model": model.check_point, "identity": identity,
                        "best_epoch": model.best_epoch, "standard_scaler": model.scaler})
        # The validation pass mirrors the original pipeline (it also fixes the
        # evaluation RNG sequence); only the test metrics are reported.
        evaluate_range(model, series, split["train_end"], split["tv_end"], seed=2021 + 101, channels=channels)
        test = evaluate_range(model, series, split["tv_end"], split["rows"], seed=2021 + 202, channels=channels)
        results = {"task": task, "seed": seed,
                   "test_mse": test["mse"], "test_mae": test["mae"],
                   "test_origins": test["origins"], "metric_space": "standardized (train-split scaler)",
                   "parameters": sum(p.numel() for p in model.model.parameters()),
                   "epochs_completed": model.epoch, "best_epoch": model.best_epoch,
                   "seconds": time.monotonic() - started,
                   "gpu": torch.cuda.get_device_name(), "torch": torch.__version__}
        base.atom_json(out / "results.json", results)
        base.atom_json(out / "status.json", {"status": "complete"})
        base.emit("completed", **results)
        return results
