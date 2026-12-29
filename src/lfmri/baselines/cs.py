"""Compressed sensing: SENSE data term with an L1 wavelet penalty, solved by FISTA."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from ..physics.coils import combine
from ..physics.fft import fft2c, ifft2c
from .zero_filled import recon_maps

# Daubechies-4 (four vanishing moments) scaling filter, orthonormal.
_LOW = [
    0.23037781330885523, 0.7148465705525415, 0.6308807679295904, -0.02798376941698385,
    -0.18703481171888114, 0.030841381835986965, 0.032883011666982945, -0.010597401784997278,
]  # fmt: skip

CYCLE = 16  # grid shifts before the sequence repeats; matches 4 wavelet levels


def _filters(device) -> torch.Tensor:
    low = torch.tensor(_LOW, device=device)
    high = low.flip(0) * torch.tensor([1.0, -1.0] * 4, device=device)
    rows = torch.stack([low, high])
    return torch.einsum("ai,bj->abij", rows, rows).reshape(4, 1, 8, 8)


def dwt(image: torch.Tensor, filters: torch.Tensor) -> torch.Tensor:
    """One periodic orthonormal level: (n, 1, h, w) to (n, 4, h/2, w/2)."""
    return F.conv2d(F.pad(image, (0, 6, 0, 6), mode="circular"), filters, stride=2)


def idwt(bands: torch.Tensor, filters: torch.Tensor) -> torch.Tensor:
    """Inverse of `dwt`: the adjoint, with the overhang wrapped around."""
    full = F.conv_transpose2d(bands, filters, stride=2)
    h, w = bands.shape[-2] * 2, bands.shape[-1] * 2
    full = torch.cat([full[..., :6, :] + full[..., h:, :], full[..., 6:h, :]], dim=-2)
    return torch.cat([full[..., :6] + full[..., w:], full[..., 6:w]], dim=-1)


def _shrink(image: torch.Tensor, threshold: torch.Tensor, filters, levels: int) -> torch.Tensor:
    """Soft-threshold the wavelet details of a complex image (slice, h, w)."""
    n = image.shape[0]
    low = torch.cat([image.real, image.imag])[:, None]
    details = []
    for _ in range(levels):
        bands = dwt(low, filters)
        low, high = bands[:, :1], bands[:, 1:]
        size = torch.sqrt(high[:n] ** 2 + high[n:] ** 2)
        gain = (1 - threshold[:, None, None, None] / size.clamp_min(1e-12)).clamp_min(0)
        details.append(high * torch.cat([gain, gain]))
    for high in reversed(details):
        low = idwt(torch.cat([low, high], dim=1), filters)
    return torch.complex(low[:n, 0], low[n:, 0])


def compressed_sensing(
    kspace: torch.Tensor,
    mask: torch.Tensor,
    weight: float,
    iterations: int = 60,
    levels: int = 4,
) -> torch.Tensor:
    """Magnitude reconstruction of k-space (slice, coil, frequency, phase).

    `weight` is relative to the largest zero-filled value of each slice. The grid
    is shifted every iteration to avoid block artefacts, with a fixed sequence, so
    the result is deterministic. The last CYCLE iterates, one per shift, are averaged:
    a single iterate keeps a pattern from its own shift that could mimic or hide a
    small lesion. Maps have unit norm, so a step size of 1 is safe.
    """
    if iterations < CYCLE:
        raise ValueError(f"need at least {CYCLE} iterations")
    masked = kspace * mask
    maps = recon_maps(masked, mask)
    filters = _filters(kspace.device)
    x = combine(ifft2c(masked), maps)
    threshold = weight * x.abs().amax((-2, -1))
    z, t, total = x, 1.0, torch.zeros_like(x)
    for i in range(iterations):
        residual = fft2c(maps * z[:, None]) * mask - masked
        step = z - combine(ifft2c(residual), maps)
        roll = (i * 5 % CYCLE, i * 11 % CYCLE)
        rolled = torch.roll(step, roll, (-2, -1))
        new = torch.roll(
            _shrink(rolled, threshold, filters, levels), (-roll[0], -roll[1]), (-2, -1)
        )
        t_new = (1 + (1 + 4 * t * t) ** 0.5) / 2
        z = new + (t - 1) / t_new * (new - x)
        x, t = new, t_new
        if i >= iterations - CYCLE:
            total += x
    return (total / CYCLE).abs()
