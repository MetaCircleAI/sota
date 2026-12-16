"""Unified registry of all 29 active OpenTS-100 champion model architectures."""
from __future__ import annotations

from torch import nn

from .causal_fir import CAUSAL_FIR_FAMILIES
from .custom_models import CUSTOM_FAMILIES
from .nonstat_and_star import NONSTAT_STAR_FAMILIES
from .periodic_lag import PERIODIC_LAG_FAMILIES
from .sparse_echo import SPARSE_ECHO_FAMILIES
from .spectral_and_patch import SPECTRAL_PATCH_FAMILIES

FAMILIES: dict[str, type[nn.Module]] = {
    **CUSTOM_FAMILIES,
    **SPECTRAL_PATCH_FAMILIES,
    **NONSTAT_STAR_FAMILIES,
    **PERIODIC_LAG_FAMILIES,
    **CAUSAL_FIR_FAMILIES,
    **SPARSE_ECHO_FAMILIES,
}


def build_backbone(family: str, length: int, horizon: int, channels: int, cfg: dict) -> nn.Module:
    """Instantiate any active OpenTS-100 champion architecture by family name."""
    if family not in FAMILIES:
        raise ValueError(f"Unknown OpenTS-100 champion family: {family!r}")
    return FAMILIES[family](int(length), int(horizon), int(channels), dict(cfg)).float()


def build_model(entry: dict) -> nn.Module:
    """Instantiate one member from a flat opents100_final_configs.json member entry."""
    length = int(entry["seq_len"] if "seq_len" in entry else entry["spec"]["seq_len"])
    horizon = int(entry["horizon"])
    channels = int(entry["channels"] if "channels" in entry else entry["spec"]["channels"])
    return build_backbone(entry["family"], length, horizon, channels, entry["config"])
