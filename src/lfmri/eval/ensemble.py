"""Ensembles of the same network trained from different seeds."""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn.functional as F

from ..config.schema import ExperimentConfig
from ..models import build_model, reconstruct
from ..train.checkpoint import load_torch

SMOOTH = 5  # pixels (4.7 mm), so that single noisy pixels do not dominate


def disagreement(members: torch.Tensor) -> torch.Tensor:
    """Relative spread between ensemble members, for images (member, slice, y, x).

    The standard deviation over members, smoothed and divided by the 99th
    percentile of the mean image. It uses nothing but the reconstructions.
    """
    if len(members) < 2:
        raise ValueError("disagreement needs at least two members")
    spread = members.std(0)[:, None]
    smooth = F.avg_pool2d(spread, SMOOTH, 1, SMOOTH // 2, count_include_pad=False)[:, 0]
    level = torch.quantile(members.mean(0).flatten(1), 0.99, dim=1).clamp_min(1e-12)
    return smooth / level[:, None, None]


class Ensemble:
    """Loads one checkpoint per seed. The reconstruction is the mean of the members."""

    def __init__(self, config: ExperimentConfig, checkpoints: list[Path], device):
        if not checkpoints:
            raise FileNotFoundError("no checkpoints given")
        self.models = []
        for path in checkpoints:
            model = build_model(config.model, config.train.amp).to(device).eval()
            model.load_state_dict(load_torch(path, device)["model"])
            self.models.append(model)

    def members(self, kspace: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        return torch.stack([reconstruct(m, kspace, mask) for m in self.models])

    def __call__(self, kspace, mask) -> tuple[torch.Tensor, torch.Tensor]:
        """Mean image and disagreement map, both (slice, y, x)."""
        members = self.members(kspace, mask)
        return members.mean(0), disagreement(members)
