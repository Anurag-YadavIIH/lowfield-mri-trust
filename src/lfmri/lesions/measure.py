"""Measurements around a known lesion site."""

from __future__ import annotations

import torch

from .insert import PIXEL_MM

HALF = 14  # half width of the patch in pixels


def _patch(image: torch.Tensor, center: tuple[int, int]) -> torch.Tensor:
    y, x = center
    return image[y - HALF : y + HALF + 1, x - HALF : x + HALF + 1]


def _geometry(size_mm: float, device):
    r = torch.arange(-HALF, HALF + 1, device=device, dtype=torch.float32)
    yy, xx = torch.meshgrid(r, r, indexing="ij")
    radius = torch.sqrt(yy**2 + xx**2) * PIXEL_MM
    ring = (radius > size_mm / 2 + 1) & (radius < max(7.0, size_mm / 2 + 3))
    return yy, xx, radius <= size_mm / 2, ring


def local_noise(image: torch.Tensor, center: tuple[int, int], size_mm: float) -> float:
    """Standard deviation in a ring around the site, after removing a linear trend."""
    yy, xx, _, ring = _geometry(size_mm, image.device)
    values = _patch(image, center)[ring]
    design = torch.stack([torch.ones_like(yy[ring]), yy[ring], xx[ring]], 1)
    fit = torch.linalg.lstsq(design.cpu(), values.cpu()[:, None]).solution
    return float((values.cpu() - (design.cpu() @ fit)[:, 0]).std())


def local_contrast(image: torch.Tensor, center: tuple[int, int], size_mm: float) -> float:
    """Mean inside the lesion relative to the ring around it: 0.2 means 20% brighter.

    This needs one reconstruction only, so it is the simple rival of ensemble
    disagreement as a sign that a lesion is missing.
    """
    _, _, core, ring = _geometry(size_mm, image.device)
    patch = _patch(image, center)
    around = float(patch[ring].mean())
    return (float(patch[core].mean()) - around) / max(around, 1e-12)
