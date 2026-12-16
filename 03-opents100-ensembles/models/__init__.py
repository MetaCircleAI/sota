"""Final-state OpenTS-100 champion model entry points (29 active architectures)."""

from .custom_models import PureCIRevINShrinkNet, SparseSpectralGatedDUET
from .model import Model
from .ortho_dual_tower import OrthoDualTower
from .registry import FAMILIES, build_backbone, build_model

__all__ = [
    "FAMILIES",
    "FrozenEnsemble",
    "Model",
    "OpenTSChampionModel",
    "OrthoDualTower",
    "PureCIRevINShrinkNet",
    "SparseSpectralGatedDUET",
    "build_backbone",
    "build_model",
]


def __getattr__(name):
    if name == "OpenTSChampionModel":
        from .tfb_runner import OpenTSChampionModel
        return OpenTSChampionModel
    if name == "FrozenEnsemble":
        from .ensemble import FrozenEnsemble
        return FrozenEnsemble
    raise AttributeError(name)
