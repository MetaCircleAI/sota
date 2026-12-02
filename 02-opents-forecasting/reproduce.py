#!/usr/bin/env python
"""Train and evaluate one released model on its OpenTS task.

Example:
    python reproduce.py --task ETTm1_h96 --seed 2021 --data-dir data/ --out runs/
"""
from __future__ import annotations

import argparse
import importlib
import json
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent
TASKS = ("ETTm1_h96", "Weather_h192", "ETTh2_h96", "CzeLan_h720")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--task", choices=TASKS, required=True)
    parser.add_argument("--seed", type=int, default=2021)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--out", type=Path, default=ROOT / "runs")
    parser.add_argument("--resume", action="store_true", help="continue from the last epoch checkpoint")
    parser.add_argument("--skip-data-check", action="store_true", help="do not verify the CSV sha256")
    args = parser.parse_args()
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Expose exactly one CUDA GPU (e.g. CUDA_VISIBLE_DEVICES=0)")

    config = json.loads((ROOT / "configs" / f"{args.task}.json").read_text())
    from training import duet_shell as base
    from training import data as datasets
    from training import train

    base.check_upstream()
    torch.set_num_threads(1)
    data_path = args.data_dir / config["data_file"]
    if not args.skip_data_check and base.sha(data_path) != config["data_sha256"]:
        raise ValueError(f"{data_path} does not match the expected sha256 (see data/README.md)")

    loader = config["loader"]
    if loader == "ett_hourly":
        series, split = datasets.load_ett_hourly(data_path)
    elif loader == "ett_minute":
        series, split = datasets.load_ett_minute(data_path)
    else:
        series, split = datasets.load_long(data_path, config["dataset"])

    model_module = importlib.import_module(f"models.{config['model']}")
    out = args.out / f"{args.task}_seed{args.seed}"
    results = train.run(task=args.task, model_class=train.make_model_class(model_module.build_experts),
                        params=config["hyperparameters"], series=series, split=split, out=out,
                        seed=args.seed, resume=args.resume, stop_after=None)
    if results is not None:
        print(f"{args.task} seed {args.seed}: test MSE {results['test_mse']:.6f}, "
              f"test MAE {results['test_mae']:.6f} -> {out / 'results.json'}")


if __name__ == "__main__":
    main()
