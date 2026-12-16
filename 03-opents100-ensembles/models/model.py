"""PyTorch model adapter accepted by TFB's transformer_adapter for all active champion families."""
from collections.abc import Mapping

import torch
from torch import nn

from .ortho_dual_tower import OrthoDualTower
from .registry import FAMILIES, build_backbone


def _dimension(name, *values):
    supplied = [v for v in values if v is not None]
    if not supplied or type(supplied[0]) is not int or supplied[0] <= 0:
        raise ValueError(f"Expected a positive integer {name}")
    if any(v != supplied[0] for v in supplied):
        raise ValueError(f"Conflicting {name} settings {supplied}")
    return supplied[0]


class Model(nn.Module):
    """Accept a TFB Config or keyword settings. The forecast has shape [B, H, C]."""

    def __init__(self, configs=None, **kwargs):
        super().__init__()
        if configs is None:
            settings = kwargs
        else:
            settings = dict(configs if isinstance(configs, Mapping) else vars(configs), **kwargs)
        arch = dict(settings.get("architecture_config") or {})
        length = _dimension("seq_len", settings.get("seq_len"), arch.get("seq_len"))
        horizon = _dimension("horizon", settings.get("pred_len"), settings.get("horizon"), arch.get("pred_len"))
        channels = _dimension("enc_in", settings.get("enc_in"), arch.get("enc_in"))
        self.family = settings.get("family", "OrthoDualTowerV21Baseline")
        if self.family == "OrthoDualTower":
            self.family = "OrthoDualTowerV21Baseline"
        if self.family not in FAMILIES:
            raise ValueError(f"Unknown OpenTS champion family {self.family!r}")
        self.network = build_backbone(self.family, length, horizon, channels, arch)

    def forward(self, history, *adapter_inputs, return_aux=False):
        with torch.amp.autocast(device_type=history.device.type, enabled=False):
            if isinstance(self.network, OrthoDualTower):
                prediction, auxiliary = self.network(history.float(), return_aux=True)
            else:
                prediction = self.network(history.float())
                aux = self.network.get_aux_loss() if self.training and hasattr(self.network, "get_aux_loss") else 0.0
                auxiliary = 0.0 if aux is None else aux
        return (prediction, auxiliary) if return_aux else prediction
