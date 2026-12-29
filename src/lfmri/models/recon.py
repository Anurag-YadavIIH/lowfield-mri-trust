"""Reconstruction networks. Both take the same inputs and return a magnitude image.

`kspace` is masked multi-coil k-space (batch, coil, frequency, phase), already
scaled by `prepare_input`; `mask` is boolean (batch, phase); `maps` are the coil
maps every method shares.
"""

from __future__ import annotations

import torch
from torch import nn

from ..baselines.zero_filled import recon_maps
from ..config.schema import UNetConfig, UnrolledConfig
from ..physics.coils import combine
from ..physics.fft import fft2c, ifft2c
from .unet import ComplexCorrection


class UNetRecon(nn.Module):
    """Corrects the coil-combined zero-filled image."""

    def __init__(self, config: UNetConfig, amp: bool = True):
        super().__init__()
        self.correct = ComplexCorrection(config.channels, config.pools, amp)

    def forward(self, kspace, mask, maps):
        image = combine(ifft2c(kspace), maps)
        return (image + self.correct(image)).abs()


class UnrolledRecon(nn.Module):
    """Alternates a data consistency step with a learned correction.

    Every cascade has its own weights and step size. The physics always runs in
    32-bit, because half precision FFTs lose low-signal detail.
    """

    def __init__(self, config: UnrolledConfig, amp: bool = True):
        super().__init__()
        self.cascades = nn.ModuleList(
            ComplexCorrection(config.channels, config.pools, amp) for _ in range(config.cascades)
        )
        self.step = nn.Parameter(torch.ones(config.cascades))

    def forward(self, kspace, mask, maps):
        lines = mask[:, None, None, :]
        image = combine(ifft2c(kspace), maps)
        for step, correct in zip(self.step, self.cascades, strict=True):
            residual = fft2c(maps * image[:, None]) * lines - kspace
            image = image - step * combine(ifft2c(residual), maps) + correct(image)
        return image.abs()


def build_model(config: UNetConfig | UnrolledConfig, amp: bool = True) -> nn.Module:
    kinds = {"unet": UNetRecon, "unrolled": UnrolledRecon}
    return kinds[config.kind](config, amp)


def prepare_input(
    masked: torch.Tensor, masks: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Scale masked k-space and estimate coil maps, using only the sampled lines.

    Returns scaled k-space, maps and the scale (batch, 1, 1) that undoes it. The
    scale is the 99th percentile of the zero-filled image, so bright scalp fat
    has little influence.
    """
    widths = masks.cpu()  # one transfer; each sample may have its own centre width
    maps = torch.cat([recon_maps(masked[i : i + 1], widths[i]) for i in range(len(masked))])
    zero_filled = combine(ifft2c(masked), maps).abs()
    scale = torch.quantile(zero_filled.flatten(1), 0.99, dim=1).clamp_min(1e-12)
    return masked / scale[:, None, None, None], maps, scale[:, None, None]


@torch.no_grad()
def reconstruct(model: nn.Module, kspace: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Magnitude images in input units for slices that share one mask, like the baselines."""
    masks = mask.expand(len(kspace), -1)
    scaled, maps, scale = prepare_input(kspace * mask, masks)
    return model(scaled, masks, maps) * scale
