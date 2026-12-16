"""Offline CPU regression tests for OpenTS-100 Ensembles (configs, models, simplex, scoreboard, privacy)."""
from __future__ import annotations

from copy import deepcopy
import hashlib
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import reproduce as verify  # noqa: E402
import scoreboard  # noqa: E402
from models import FAMILIES, FrozenEnsemble, Model, OpenTSChampionModel  # noqa: E402
from models.ensemble_stacker import choose, solve_reg_simplex, solve_simplex  # noqa: E402


@pytest.fixture(autouse=True, scope="module")
def cpu():
    with verify.cpu_checks():
        yield


@pytest.mark.parametrize("family", sorted(FAMILIES))
def test_active_family_forward_backward(family):
    verify.check_family(family)


def test_all_100_final_configs_and_member_instantiation():
    total_members = verify.check_final_configs()
    assert total_members == 375


def test_frozen_ensemble_heterogeneous_lookback_forward():
    cfg_doc = verify.final_configs()
    task = next(t for t in cfg_doc["tasks"] if (t["dataset"], t["horizon"]) == ("ETTh1", 96))
    meta = cfg_doc["datasets"]["ETTh1"]
    model = FrozenEnsemble(task, 71, meta).eval()
    x = torch.randn(2, model.max_seq_len, model.channels)
    with torch.no_grad():
        forecast = model(x)
        expected = sum(
            w * member(x[:, -L:, :])
            for w, member, L in zip(model.weights, model.members, model.seq_lens)
        )
    torch.testing.assert_close(forecast, expected)
    assert forecast.shape == (2, 96, model.channels)


def test_ensemble_refit_uses_registered_prefix_and_aligned_validation_errors():
    task = {
        "dataset": "Synthetic",
        "horizon": 4,
        "weights_by_seed": {"89": [0.5, 0.5]},
        "members": [
            {
                "candidate_id": "m0",
                "family": "PureCIRevINShrinkNet",
                "seq_len": 12,
                "horizon": 4,
                "channels": 3,
                "batch_size": 8,
                "patience": 2,
                "max_epochs": 1,
                "aux_weight": 0.0,
                "optimizer_recipe": {"optimizer": "adamw", "lr": 1e-3, "loss": "mae", "lradj": "cos20"},
                "config": {"d_model": 8},
            },
            {
                "candidate_id": "m1",
                "family": "InvertedChannelFormerNet",
                "seq_len": 16,
                "horizon": 4,
                "channels": 3,
                "batch_size": 8,
                "patience": 2,
                "max_epochs": 1,
                "aux_weight": 0.0,
                "optimizer_recipe": {"optimizer": "adamw", "lr": 1e-3, "loss": "mae", "lradj": "cos20"},
                "config": {"width": 8, "heads": 2, "rank": 2, "dropout": 0.1, "period": 4},
            },
        ],
    }
    meta = {"train_end": 60, "val_end": 80}
    raw = np.random.default_rng(89).normal(size=(80, 3)).astype("<f8")
    raw[:, 0] = 4.0
    task["validation_data_sha256"] = hashlib.sha256(raw.tobytes()).hexdigest()
    model = FrozenEnsemble(deepcopy(task), 89, meta)
    with pytest.raises(ValueError):
        model.forecast_fit(raw[::-1])
    with pytest.raises(ValueError):
        model.forecast_fit(np.concatenate([raw, raw[-1:]]))
    model.forecast_fit(raw, reg_frac=0.0, max_weight=1.0)
    np.testing.assert_allclose(model.mean.numpy(), raw[:60].mean(0))
    values = torch.from_numpy(((raw - model.mean.numpy()) / model.scale.numpy()).astype(np.float32))
    histories = torch.stack([values[i - 16 : i] for i in range(60, 77)])
    targets = torch.stack([values[i : i + 4] for i in range(60, 77)])
    with torch.no_grad():
        errors = np.stack(
            [
                (member(histories[:, -L:, :]).double() - targets).flatten().numpy()
                for member, L in zip(model.members, model.seq_lens)
            ]
        )
        fitted = solve_simplex(errors @ errors.T / errors.shape[1])
        np.testing.assert_allclose(model.weights.numpy(), fitted, atol=1e-6, rtol=0)
        forecast = model.forecast(raw[-16:])
        expected = model(values[-16:][None])[0].numpy() * model.scale.numpy() + model.mean.numpy()
        np.testing.assert_allclose(forecast, expected)


def test_simplex_and_bounded_simplex_optima():
    verify.check_simplex()
    g = np.diag([0.2, 0.5, 0.9, 1.5])
    w = solve_reg_simplex(g, reg_frac=0.005, max_weight=0.45)
    assert w.max() <= 0.45 + 1e-9 and w.min() >= -1e-12 and abs(w.sum() - 1.0) < 1e-12


@pytest.mark.parametrize("gram", [[[1, 2], [0, 1]], [[1, 2], [2, 1]], [[float("nan")]]])
def test_simplex_rejects_invalid_grams(gram):
    with pytest.raises(ValueError):
        solve_simplex(gram)


def test_freeze_ranks_distinct_families_and_requires_validation_gain():
    entries = [
        dict(candidate_id=name, family=family)
        for name, family in [("r1", "A"), ("duplicate", "A"), ("second", "B"), ("third", "C"), ("fourth", "D")]
    ]
    assert choose(entries, [np.ones((5, 5))] * 2)["indices"] == [0]
    gram = np.diag([1.0, 0.9, 1.1, 1.2, 1.3])
    decision = choose(entries, [gram, gram])
    assert decision["indices"] == [1, 2, 3, 4]
    assert decision["mean_val_mse"] < 0.9 * 0.995
    near = np.array([[1.0, 0.999], [0.999, 1.0]])
    assert choose([entries[0], entries[2]], [near, near])["indices"] == [0]


def test_tfb_native_fit_forecast_and_train_only_scaler():
    data = np.random.default_rng(71).normal(size=(80, 3))
    data[60:] += 2.0
    data[:, 0] = 4.0
    args = dict(
        family="PureCIRevINShrinkNet",
        architecture_config={"d_model": 8},
        seq_len=12,
        horizon=4,
        enc_in=3,
        seed=71,
        device="cpu",
        batch_size=8,
        protocol_train_end=60,
        protocol_val_end=80,
        num_epochs=2,
        patience=2,
    )
    model = OpenTSChampionModel(**args)
    with pytest.raises(ValueError):
        model.forecast_fit(data, train_ratio_in_tv=0.5)
    model.forecast_fit(data, train_ratio_in_tv=0.75)
    np.testing.assert_allclose(model.mean_, data[:60].mean(axis=0))
    np.testing.assert_allclose(model.scale_[1:], data[:60].std(axis=0)[1:])
    assert model.scale_[0] == 1.0
    forecast = model.forecast(4, data)
    assert forecast.shape == (4, 3) and np.isfinite(forecast).all()
    batch = SimpleNamespace(make_batch=lambda size, length: {"input": data[None, -length:]})
    np.testing.assert_allclose(model.batch_forecast(4, batch)[0], forecast)
    assert model.history_ and model.best_epoch_ in (1, 2)
    with pytest.raises(ValueError):
        model.forecast(5, data)


def test_tfb_transformer_adapter_call_signature():
    config = SimpleNamespace(
        seq_len=16, pred_len=4, enc_in=3, family="PureCIRevINShrinkNet", architecture_config={"d_model": 8}
    )
    adapter = Model(config).eval()
    x = torch.randn(2, 16, 3)
    with torch.no_grad():
        out = adapter(x, torch.zeros(2, 16, 4), torch.zeros(2, 4, 3), torch.zeros(2, 4, 4))
        torch.testing.assert_close(out, adapter(x))
    assert out.shape == (2, 4, 3) and out.dtype == torch.float32


def test_privacy_and_public_scoreboard():
    verify.check_package_files()
    sb = scoreboard.load_scoreboard()
    s = sb.summary()
    assert s["paired"] == 100 and s["wins"] == 59 and s["dataset_wins"] == 14 and s["lodo_under_1"] == 25
    assert s["geometric_mean_ratio"] < 0.9821


def test_check_entrypoint(capsys):
    verify.main(["--check"])
    assert "PASS" in capsys.readouterr().out
