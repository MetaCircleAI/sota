#!/usr/bin/env python3
"""Offline CPU verification and inspection CLI for OpenTS-100 Ensembles.

Examples:
    python3 reproduce.py --check
    python3 reproduce.py --list
    python3 reproduce.py --task PEMS08_h192
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import csv
import json
import math
from pathlib import Path
import re
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from models.ensemble import FrozenEnsemble  # noqa: E402
from models.ensemble_stacker import solve_reg_simplex, solve_simplex  # noqa: E402
from models.registry import FAMILIES, build_backbone  # noqa: E402
import scoreboard  # noqa: E402

CONFIGS_PATH = HERE / "configs" / "opents100_final_configs.json"
SUMMARY_PATH = HERE / "results" / "opents100_summary.json"
CSV_PATH = HERE / "results" / "opents100_results.csv"
SEEDS = (2021, 71, 89)

PRIVACY = re.compile(
    "|".join(
        (
            r"(?<![.\w])(?:[0-9]{1,3}\.){3}[0-9]{1,3}(?![.\w])",
            r"/(?:Users|home|root|private/var/folders)/",
            r"[A-Za-z]:[\\/]Users[\\/]",
            "GPT_GE_" + "API_KEY",
            r"-----BEGIN [A-Z ]*PRIVATE KEY-----",
            r"\bsk-(?:proj-)?[\w-]{18,}",
            r"\b(?:gh[pousr]_|github_pat_)[\w]{16,}",
            r"\b(?:AKIA|ASIA)[A-Z0-9]{16}\b",
            r"(?i:\b(?:api[_-]?key|token|password|secret)\s*[=:]\s*[\x22\x27][^\s\x22\x27]{8,})",
            r"\b(?:ssh|scp)\s+[^\n]*(?:-[pP]\s*[0-9]+|[a-z_]+@)",
        )
    )
)


def read_json(path: Path) -> dict:
    return json.loads(path.read_bytes())


def final_configs() -> dict:
    return read_json(CONFIGS_PATH)


def final_summary() -> dict:
    return read_json(SUMMARY_PATH)


@contextmanager
def cpu_checks():
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(2021)
            yield
    finally:
        torch.set_num_threads(threads)


def check_package_files():
    allowed_suffixes = {".py", ".md", ".json", ".csv", ".txt", ".png", ".svg"}
    for file in sorted(HERE.rglob("*")):
        assert not file.is_symlink(), f"Unexpected symlink: {file.name}"
        if not file.is_file():
            continue
        if "__pycache__" in file.parts or ".pytest_cache" in file.parts:
            continue
        if file.name == ".gitignore":
            continue
        rel = file.relative_to(HERE)
        assert file.suffix in allowed_suffixes, f"Unexpected file: {rel}"
        if file.suffix in (".png", ".svg"):
            continue
        raw = file.read_bytes()
        if file.suffix == ".json":
            assert len(raw) < 500_000, f"Oversized JSON ({len(raw)} bytes): {rel}"
        content = raw.decode("utf-8")
        match = PRIVACY.search(content)
        assert not match, f"Private identifier at {rel}:{content.count(chr(10), 0, match.start()) + 1}"


def check_final_configs() -> int:
    """Verify all 100 flat tasks, instantiate all active members on CPU, and cross-check summary & CSV."""
    cfg_doc = final_configs()
    sum_doc = final_summary()
    assert cfg_doc["seeds"] == sum_doc["seeds"] == list(SEEDS)
    assert cfg_doc["total_tasks"] == len(cfg_doc["tasks"]) == 100
    assert set(cfg_doc["active_families"]) == set(FAMILIES.keys())

    sum_by_key = {(r["dataset"], int(r["horizon"])): r for r in sum_doc["tasks"]}
    cfg_by_key = {(r["dataset"], int(r["horizon"])): r for r in cfg_doc["tasks"]}
    assert cfg_by_key.keys() == sum_by_key.keys() and len(cfg_by_key) == 100

    csv_rows = {}
    with CSV_PATH.open("r", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            csv_rows[(r["dataset"], int(r["horizon"]))] = r
    assert set(csv_rows.keys()) == set(cfg_by_key.keys())

    seen_families = set()
    total_members = 0
    for key, task in sorted(cfg_by_key.items()):
        ds, h = key
        srow = sum_by_key[key]
        crow = csv_rows[key]
        members = task["members"]
        assert 1 <= len(members) <= 4 and len(members) == task["ensemble_size"], key
        assert task["families"] == [m["family"] for m in members] == srow["families"], key
        assert set(task["weights_by_seed"]) == {str(s) for s in SEEDS}, key
        for s in SEEDS:
            w = task["weights_by_seed"][str(s)]
            assert len(w) == len(members) and min(w) >= -1e-12 and abs(sum(w) - 1.0) < 1e-6, (key, s)
            assert math.isclose(
                task["test_mse_by_seed"][str(s)], srow["mse"][SEEDS.index(s)], rel_tol=1e-12, abs_tol=1e-12
            ), (key, s)
        assert math.isclose(task["mean_3seed_mse"], srow["mean_mse"], rel_tol=1e-12, abs_tol=1e-12), key
        assert math.isclose(task["mean_3seed_mae"], srow["mean_mae"], rel_tol=1e-12, abs_tol=1e-12), key
        assert abs(float(crow["ours_mse_3seed"]) - srow["mean_mse"]) < 1e-6, key
        assert abs(float(crow["public_best_mse"]) - srow["public_best_mse"]) < 1e-6, key

        ens = FrozenEnsemble(task, SEEDS[0], cfg_doc["datasets"][ds])
        counts = [sum(p.numel() for p in m.parameters()) for m in ens.members]
        assert counts == task["member_parameters"] == srow["member_parameters"], (key, counts)
        assert sum(counts) == task["total_parameters"] == srow["parameters"], key
        for m in members:
            seen_families.add(m["family"])
            for ik in ("inner_family", "backbone_family"):
                if m["config"].get(ik):
                    seen_families.add(m["config"][ik])
        total_members += len(members)

    assert seen_families == set(FAMILIES.keys()), f"Family mismatch: {seen_families ^ set(FAMILIES.keys())}"
    return total_members


def _compact_family_instance(family: str):
    cfg_doc = final_configs()
    candidates = []
    for task in cfg_doc["tasks"]:
        for m in task["members"]:
            if m["family"] == family:
                candidates.append(m)
            elif m["config"].get("inner_family") == family:
                candidates.append(
                    {
                        "family": family,
                        "seq_len": m["seq_len"],
                        "horizon": m["horizon"],
                        "channels": m["channels"],
                        "config": dict(m["config"]["inner_config"]),
                        "aux_weight": m.get("aux_weight", 0.0),
                    }
                )
    assert candidates, f"No active entry found for family {family}"
    entry = min(candidates, key=lambda m: int(m["seq_len"]) * int(m["channels"]) * int(m["horizon"]))
    seq_len = int(entry["seq_len"])
    horizon = int(entry["horizon"])
    channels = int(entry["channels"])
    cfg = json.loads(json.dumps(entry["config"]))
    model = build_backbone(family, seq_len, horizon, channels, cfg)
    return model, (seq_len, horizon, channels), float(entry.get("aux_weight", 0.0))


def check_family(family: str):
    """Verify FP32 forward shape, finiteness, and (for trainable models) backward gradients on CPU."""
    model, (length, horizon, channels), aux_weight = _compact_family_instance(family)
    if hasattr(model, "bind_train_stats"):
        model.bind_train_stats(torch.randn(max(length + horizon + 8, 96), channels, dtype=torch.float32))
    is_closed_form = bool(getattr(model, "is_closed_form", False))
    trainable_params = [p for p in model.parameters() if p.requires_grad]

    if is_closed_form or not trainable_params:
        model.eval()
        with torch.no_grad():
            x = torch.randn(1, length, channels, dtype=torch.float32)
            out = model(x)
        assert out.shape == (1, horizon, channels) and out.dtype == torch.float32, family
        assert torch.isfinite(out).all(), family
        return

    model.train()
    x = torch.randn(1, length, channels, dtype=torch.float32, requires_grad=True)
    out = model(x)
    aux = model.get_aux_loss() if hasattr(model, "get_aux_loss") else 0.0
    aux = 0.0 if aux is None else aux
    assert out.shape == (1, horizon, channels) and out.dtype == torch.float32, family
    assert torch.isfinite(out).all(), family
    (out.square().mean() + aux_weight * aux).backward()
    assert x.grad is not None and torch.isfinite(x.grad).all(), family
    grads = [p.grad for p in trainable_params if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads), family
    assert any(torch.count_nonzero(g) > 0 for g in grads), family


def check_simplex():
    rng = np.random.default_rng(89)
    truth = rng.normal(size=127)
    basis, _ = np.linalg.qr(rng.normal(size=(len(truth), 4)))
    preds = truth[:, None] + basis * [1.0, 2.0, 3.0, 4.0]
    for k in (1, 2, 3, 4):
        residuals = preds[:, :k] - truth[:, None]
        gram = residuals.T @ residuals / len(truth)
        weights = solve_simplex(gram)
        expected = 1.0 / np.arange(1.0, k + 1) ** 2
        np.testing.assert_allclose(weights, expected / expected.sum(), rtol=0, atol=1e-11)
        assert np.min(weights) >= 0 and abs(weights.sum() - 1.0) < 1e-12
        mse = np.mean((preds[:, :k] @ weights - truth) ** 2)
        assert abs(weights @ gram @ weights - mse) < 1e-12
    g4 = np.diag([0.1, 1.0, 1.2, 1.4])
    w_cap = solve_reg_simplex(g4, reg_frac=0.005, max_weight=0.45)
    assert w_cap.min() >= -1e-12 and w_cap.max() <= 0.45 + 1e-9 and abs(w_cap.sum() - 1.0) < 1e-12
    np.testing.assert_array_equal(solve_simplex([[1.0, 2.0], [2.0, 4.0]]), [1.0, 0.0])


def inspect_task(task_spec: str, seed: int = 2021):
    if "_h" not in task_spec:
        raise SystemExit(f"Expected <Dataset>_h<Horizon> (e.g. PEMS08_h192), got: {task_spec}")
    ds, h_str = task_spec.rsplit("_h", 1)
    h = int(h_str)
    cfg_doc = final_configs()
    sum_doc = final_summary()
    task = next((t for t in cfg_doc["tasks"] if t["dataset"] == ds and int(t["horizon"]) == h), None)
    if task is None:
        raise SystemExit(f"Unknown task: {task_spec}")
    srow = next(r for r in sum_doc["tasks"] if r["dataset"] == ds and int(r["horizon"]) == h)
    with cpu_checks():
        ens = FrozenEnsemble(task, seed, cfg_doc["datasets"][ds]).eval()
        x = torch.zeros(1, ens.max_seq_len, ens.channels, dtype=torch.float32)
        with torch.no_grad():
            y = ens(x)
    print(f"Task:            {ds}_h{h} (channels={ens.channels}, max_seq_len={ens.max_seq_len})")
    print(f"3-Seed Test MSE: {srow['mean_mse']:.6f} vs Public SOTA {srow['public_best_mse']} ({(srow['vs_public_ratio'] - 1) * 100:+.2f}%)")
    print(f"Total Params:    {task['total_parameters']:,} ({task['ensemble_size']} members)")
    for idx, (m, w, p) in enumerate(zip(task["members"], task["weights_by_seed"][str(seed)], task["member_parameters"])):
        print(f"  [{idx}] {m['family']} | seq_len={m['seq_len']} | weight(seed={seed})={w:.4f} | params={p:,}")
    print(f"CPU Dry-Run Out: shape={tuple(y.shape)}, dtype={y.dtype}, finite={bool(torch.isfinite(y).all())}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--check", action="store_true", help="run all offline CPU, scoreboard, and privacy checks")
    group.add_argument("--list", action="store_true", help="list all 100 tasks with 3-seed MSE vs Public SOTA")
    group.add_argument("--task", type=str, help="inspect and CPU dry-run one task (e.g. PEMS08_h192)")
    parser.add_argument("--seed", type=int, default=2021, choices=SEEDS)
    args = parser.parse_args(argv)

    if args.list:
        sb = scoreboard.load_scoreboard(SUMMARY_PATH)
        for (ds, h), row in sorted(sb.rows.items()):
            pct = (row["vs_public_ratio"] - 1.0) * 100.0
            print(f"{ds}_h{h:<4d}  ours={row['mean_mse']:.6f}  public={row['public_best_mse']:<8}  {pct:+6.2f}%  k={row['ensemble_size']}")
        return

    if args.task:
        inspect_task(args.task, seed=args.seed)
        return

    if not __debug__:
        parser.error("verification requires Python assertions enabled")
    check_package_files()
    with cpu_checks():
        total_members = check_final_configs()
        for family in sorted(FAMILIES):
            check_family(family)
    check_simplex()
    sb = scoreboard.load_scoreboard(SUMMARY_PATH)
    pub = sb.summary()
    print(
        f"PASS · 100 tasks ({total_members} active members, {len(FAMILIES)} families), "
        f"vs Public SOTA GM {pub['geometric_mean_ratio']:.6f} ({(pub['geometric_mean_ratio'] - 1.0) * 100:+.2f}%), "
        f"wins {pub['wins']}/100, datasets {pub['dataset_wins']}/25 ({pub['full_dataset_sweeps']} 4/4 sweeps), "
        f"LODO {pub['lodo_under_1']}/25 (worst -{pub['lodo_worst']['dataset']}={pub['lodo_worst']['gm']:.6f})"
    )


if __name__ == "__main__":
    main()
