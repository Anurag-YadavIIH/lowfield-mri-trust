"""Adding a synthetic lesion to multi-coil k-space, before undersampling."""

from __future__ import annotations

import torch

from ..data.volumes import ACQUIRED
from ..physics.coils import coil_maps
from ..physics.fft import fft2c

PIXEL_MM = 240 / 256  # zero-filled grid, both in-plane directions
# Wider than the maps used for reconstruction, so insertion and reconstruction differ.
INSERT_MAP_WIDTH = 48


def disc_profile(
    center: tuple[float, float],
    diameter_mm: float,
    shape: tuple[int, int] = (256, 256),
    edge_mm: float = 1.0,
    oversample: int = 8,
    device: str | torch.device = "cpu",
) -> torch.Tensor:
    """Disc with values in [0, 1] and a linear edge, half height at the given diameter.

    It is averaged from a finer grid, so small lesions keep the right area.
    """
    sub = (torch.arange(oversample, device=device) + 0.5) / oversample - 0.5
    ys = (torch.arange(shape[0], device=device)[:, None] + sub).flatten() - center[0]
    xs = (torch.arange(shape[1], device=device)[:, None] + sub).flatten() - center[1]
    radius = torch.sqrt(ys[:, None] ** 2 + xs[None] ** 2) * PIXEL_MM
    fine = ((diameter_mm / 2 - radius) / edge_mm + 0.5).clamp(0, 1)
    return fine.reshape(shape[0], oversample, shape[1], oversample).mean((1, 3)).to(torch.float32)


def lesion_amplitude(
    reference: torch.Tensor, center: tuple[int, int], contrast: float, radius: int = 5
) -> float:
    """Signal change for a fractional contrast, relative to the local reference mean."""
    y, x = center
    patch = reference[y - radius : y + radius + 1, x - radius : x + radius + 1]
    return contrast * float(patch.mean())


def insert_lesion(
    kspace: torch.Tensor,
    contrast_name: str,
    profiles: torch.Tensor,
    amplitudes: torch.Tensor,
    maps: torch.Tensor | None = None,
) -> torch.Tensor:
    """Add lesions to k-space (slice, coil, frequency, phase).

    `profiles` is (slice, frequency, phase) and `amplitudes` is (slice,). The lesion
    passes through the coil maps and the acquired columns only, so it is blurred by
    the scanner's resolution like real tissue.
    """
    if maps is None:
        maps = coil_maps(kspace, INSERT_MAP_WIDTH, INSERT_MAP_WIDTH)
    image = (profiles * amplitudes[:, None, None]).to(kspace.dtype)
    added = fft2c(maps * image[:, None])
    start, stop = ACQUIRED[contrast_name]
    added[..., :start] = 0
    added[..., stop:] = 0
    return kspace + added
